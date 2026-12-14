"""A tiny causal Transformer, with NumPy inference and a deliberately limited vocabulary."""
import numpy as np
from .models import softmax,linear
TOKENS=['<pad>','<bos>','<eos>','<sep>','sum','max','parity','report','total','largest','even','odd']+[str(i) for i in range(39)]
TOKEN={s:i for i,s in enumerate(TOKENS)}
DIM=48; HEADS=4; BLOCKS=2; CONTEXT=16

def prompt(task,a,b):
    if task=='report':
        # Ground report generation on separately computed facts. Do not rely on neural arithmetic.
        return [TOKEN['<bos>'],TOKEN['report'],TOKEN[str(a+b)],TOKEN[str(max(a,b))],TOKEN['even' if (a+b)%2==0 else 'odd'],TOKEN['<sep>']]
    return [TOKEN['<bos>'],TOKEN[task],TOKEN[str(a)],TOKEN[str(b)],TOKEN['<sep>']]
def target(task,a,b):
    total=a+b; parity='even' if total%2==0 else 'odd'
    answer={'sum':[str(total)],'max':[str(max(a,b))],'parity':[parity],'report':['total',str(total),'largest',str(max(a,b)),'parity',parity]}[task]
    return [TOKEN[t] for t in answer]+[TOKEN['<eos>']]
def decode(ids): return ' '.join(TOKENS[int(i)] for i in ids if int(i) not in (0,1,2,3))
def norm(x,w,b): return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*w+b
def gelu(x): return .5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)))
def forward(ids,weights):
    ids=np.asarray(ids,dtype=int); x=weights['embed'][ids]+weights['pos'][:len(ids)]; n=len(ids); dh=DIM//HEADS
    for i in range(BLOCKS):
        p=f'b{i}_'; h=norm(x,weights[p+'ln1w'],weights[p+'ln1b']); qkv=linear(h,weights[p+'qkvw'],weights[p+'qkvb']).reshape(n,3,HEADS,dh).transpose(1,2,0,3)
        q,k,v=qkv; scores=q@k.transpose(0,2,1)/np.sqrt(dh); scores=np.where(np.triu(np.ones((n,n),dtype=bool),1),-1e9,scores)
        att=(softmax(scores)@v).transpose(1,0,2).reshape(n,DIM); x=x+linear(att,weights[p+'ow'],weights[p+'ob'])
        h=norm(x,weights[p+'ln2w'],weights[p+'ln2b']); x=x+linear(gelu(linear(h,weights[p+'f1w'],weights[p+'f1b'])),weights[p+'f2w'],weights[p+'f2b'])
    return linear(norm(x,weights['lnw'],weights['lnb']),weights['headw'],weights['headb'])
def generate(task,a,b,w):
    ids=prompt(task,a,b); output=[]
    for _ in range(9):
        nxt=int(np.argmax(forward(ids,w)[-1])); output.append(nxt)
        if nxt==TOKEN['<eos>']: break
        ids.append(nxt)
    return output

def evaluate_text(task,a,b,w):
    out=generate(task,a,b,w); expected=target(task,a,b)
    return {'generated':decode(out),'expected':decode(expected),'exact_match':out==expected,'generated_ids':out}
