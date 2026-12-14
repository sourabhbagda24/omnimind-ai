"""Numerical CPU inference. No pickle, torch or remote code needed at runtime."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
MODELS=('logistic','svm','cnn','student','int8','adaptive')
def softmax(x):
    x=np.asarray(x); z=np.exp(x-x.max(axis=-1,keepdims=True)); return z/z.sum(axis=-1,keepdims=True)
def linear(x,w,b): return x@w.T+b
def conv(x,w,b):
    p=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    v=sliding_window_view(p,(3,3),axis=(2,3))
    return np.einsum('nchwkl,ockl->nohw',v,w,optimize=True)+b[None,:,None,None]
def pool(x):
    n,c,h,w=x.shape; return x.reshape(n,c,h//2,2,w//2,2).max(axis=(3,5))
def cnn(x,a):
    h=pool(np.maximum(conv(x.reshape(-1,1,8,8),a['cnn_c1w'],a['cnn_c1b']),0))
    h=pool(np.maximum(conv(h,a['cnn_c2w'],a['cnn_c2b']),0))
    return linear(h.reshape(len(x),-1),a['cnn_fw'],a['cnn_fb'])
def quant_linear(x,wq,ws,b):
    xs=np.maximum(np.max(np.abs(x),axis=-1,keepdims=True)/127,1e-8).astype(np.float32)
    xq=np.clip(np.rint(x/xs),-127,127).astype(np.int8)
    accum=xq.astype(np.int32)@wq.astype(np.int32).T
    return accum.astype(np.float32)*xs*ws[None,:]+b
def logits(name,x,a):
    x=np.asarray(x,dtype=np.float32).reshape(-1,64)
    if name=='logistic': return linear(x,a['lr_w'],a['lr_b'])
    if name=='svm':
        sv=a['sv']; d=np.maximum((x*x).sum(1)[:,None]+(sv*sv).sum(1)[None,:]-2*x@sv.T,0)
        return np.exp(-float(a['sv_gamma'])*d)@a['sv_coef'].T+a['sv_bias']
    if name=='cnn': return cnn(x,a)
    if name=='student': return linear(np.maximum(linear(x,a['s_w1'],a['s_b1']),0),a['s_w2'],a['s_b2'])
    if name=='int8': return quant_linear(np.maximum(quant_linear(x,a['q_w1'],a['q_s1'],a['s_b1']),0),a['q_w2'],a['q_s2'],a['s_b2'])
    raise ValueError('Unknown model')
def forest_probabilities(x, weights):
    rows = np.asarray(x, dtype=np.float32).reshape(-1, 64)
    nodes = np.broadcast_to(weights['rf_roots'], (len(rows), len(weights['rf_roots']))).copy()
    row, tree = np.nonzero(weights['rf_left'][nodes] >= 0)
    while row.size:
        active = nodes[row, tree]
        go_left = rows[row, weights['rf_feature'][active]] <= weights['rf_threshold'][active]
        nodes[row, tree] = np.where(go_left, weights['rf_left'][active], weights['rf_right'][active])
        row, tree = np.nonzero(weights['rf_left'][nodes] >= 0)
    counts = weights['rf_counts'][nodes]
    return (counts / counts.sum(axis=-1, keepdims=True)).mean(axis=1)


def probabilities(name,x,a):
    if name == 'random_forest': return forest_probabilities(x, a)
    return softmax(logits(name,x,a)/float(a['temp_'+name]))
def route_state(p,x,stage):
    p=np.asarray(p,dtype=np.float32).reshape(10); x=np.asarray(x,dtype=np.float32).reshape(64)
    return np.r_[p,np.sort(p)[-1]-np.sort(p)[-2],x.mean(),x.std(),float(stage)].astype(np.float32)
def q_values(state,a): return linear(np.maximum(linear(np.asarray(state,dtype=np.float32),a['r_w1'],a['r_b1']),0),a['r_w2'],a['r_b2'])
def adaptive(x,a):
    x=np.asarray(x,dtype=np.float32).reshape(1,64); p=probabilities('int8',x,a)[0]; trace=['int8']; cost=.03
    q=q_values(route_state(p,x,0),a); action=int(np.argmax(q))
    if action==1:
        p=probabilities('svm',x,a)[0]; trace.append('svm'); cost+=.05
        q=q_values(route_state(p,x,1),a); action=0 if q[0]>=q[2] else 2
    if action==2:
        p=probabilities('cnn',x,a)[0]; trace.append('cnn'); cost+=.14
    return p,trace,cost
def predict(name,x,a):
    if name=='adaptive': return adaptive(x,a)
    return probabilities(name,x,a)[0],[name],None
def occlusion(name,x,a,label):
    x=np.asarray(x,dtype=np.float32).reshape(64); baseline=probabilities(name,x[None],a)[0,label]
    batch=np.repeat(x[None],64,axis=0); batch[np.arange(64),np.arange(64)]=0
    return (baseline-probabilities(name,batch,a)[:,label]).reshape(8,8).tolist()
