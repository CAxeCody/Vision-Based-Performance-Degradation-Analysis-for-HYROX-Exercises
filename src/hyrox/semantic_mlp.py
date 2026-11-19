"""Small optional NumPy MLP: 6->8->4->3, weighted CE, dropout, AdamW.

No learning dependency in the production pipeline. JSON checkpoints carry exact
exercise/feature semantics; Wall Ball Torch weights cannot be loaded as lunges.
"""
from pathlib import Path
import json
import math
import numpy as np
from .pose import file_hash

SHAPES = ((6,8),(8,),(8,4),(4,),(4,3),(3,))


def initialize(seed, n_classes=3):
    if n_classes not in (2,3):raise ValueError('Two or three output classes required')
    rng = np.random.default_rng(seed)
    shapes = SHAPES[:4]+((4,n_classes),(n_classes,))
    return [rng.normal(0,np.sqrt(2/shape[0]),size=shape) if len(shape)==2 else np.zeros(shape)
            for shape in shapes]


def forward(x, weights, *, rng=None, dropout=.1):
    w1,b1,w2,b2,w3,b3 = weights
    z1 = x@w1+b1
    mask = (rng.random(z1.shape)>=dropout)/(1-dropout) if rng is not None and dropout else np.ones_like(z1)
    h1 = np.maximum(z1,0)*mask
    z2 = h1@w2+b2
    h2 = np.maximum(z2,0)
    logits = h2@w3+b3
    exp = np.exp(logits-logits.max(axis=1,keepdims=True))
    return exp/exp.sum(axis=1,keepdims=True),(x,z1,mask,h1,z2,h2)


def loss_gradients(x,y,weights,class_weights,*,rng=None):
    scores,(x,z1,mask,h1,z2,h2) = forward(x,weights,rng=rng)
    sample_weights = class_weights[y]
    normalized = sample_weights/sample_weights.sum()
    loss = -np.sum(normalized*np.log(np.maximum(scores[np.arange(len(y)),y],1e-300)))
    delta = scores.copy()
    delta[np.arange(len(y)),y] -= 1
    delta *= normalized[:,None]
    g3,gb3 = h2.T@delta,delta.sum(axis=0)
    d2 = (delta@weights[4].T)*(z2>0)
    g2,gb2 = h1.T@d2,d2.sum(axis=0)
    d1 = (d2@weights[2].T)*mask*(z1>0)
    return float(loss),[x.T@d1,d1.sum(axis=0),g2,gb2,g3,gb3]


def train(x,y,*,seed=5810,epochs=400,lr=.005,weight_decay=.001,n_classes=3):
    x,y = np.asarray(x,float),np.asarray(y)
    if x.ndim!=2 or x.shape[1]!=6 or not np.isfinite(x).all() or len(x)==0:
        raise ValueError('Finite N by 6 training inputs required')
    if n_classes not in (2,3) or y.shape!=(len(x),) or not np.issubdtype(y.dtype,np.integer) or set(y.tolist())!=set(range(n_classes)):
        raise ValueError('Training needs every declared human class')
    if type(epochs) is not int or epochs<1 or not math.isfinite(lr) or lr<=0 or not math.isfinite(weight_decay) or weight_decay<0:
        raise ValueError('Invalid optimizer configuration')
    mean,scale = x.mean(axis=0),x.std(axis=0)
    scale[scale<1e-8] = 1.
    standardized = (x-mean)/scale
    counts = np.bincount(y,minlength=n_classes)
    class_weights = len(y)/(n_classes*counts)
    weights = initialize(seed,n_classes)
    rng = np.random.default_rng(seed+1)
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    history = []
    for epoch in range(1,epochs+1):
        _,gradients = loss_gradients(standardized,y,weights,class_weights,rng=rng)
        for i,(w,g) in enumerate(zip(weights,gradients)):
            first[i] = .9*first[i]+.1*g
            second[i] = .999*second[i]+.001*g*g
            w *= 1-lr*weight_decay
            w -= lr*(first[i]/(1-.9**epoch))/(np.sqrt(second[i]/(1-.999**epoch))+1e-8)
        loss,_ = loss_gradients(standardized,y,weights,class_weights)
        if not np.isfinite(loss) or any(not np.isfinite(w).all() for w in weights):
            raise ValueError('Nonfinite training state')
        history.append(dict(epoch=epoch,training_balanced_ce=loss))
    return weights,dict(mean=mean.tolist(),scale=scale.tolist()),history


class SemanticMLP:
    def __init__(self,path,*,exercise,features,classes,meanings,feature_version):
        self.path = Path(path)
        self.sha256 = file_hash(self.path)
        ck = json.loads(self.path.read_text(encoding='utf-8'))
        if len(classes) not in (2,3) or len(set(classes))!=len(classes):
            raise ValueError('Invalid class scope')
        expected = dict(format='numpy_semantic_mlp_v1',architecture=[6,8,4,len(classes)],exercise=exercise,
            features=list(features),classes=list(classes),label_semantics=meanings,feature_version=feature_version)
        if any(ck.get(k)!=v for k,v in expected.items()):
            raise ValueError('Incompatible exercise, feature or semantic model contract')
        self.classes,self.seed = tuple(classes),ck['seed']
        self.mean = np.asarray(ck['normalization']['mean'],float)
        self.scale = np.asarray(ck['normalization']['scale'],float)
        if self.mean.shape!=(6,) or self.scale.shape!=(6,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or np.any(self.scale<=0):
            raise ValueError('Invalid training normalization')
        self.weights = [np.asarray(w,float) for w in ck['weights']]
        shapes = SHAPES[:4]+((4,len(classes)),(len(classes),))
        if len(self.weights)!=6 or any(w.shape!=shape or not np.isfinite(w).all() for w,shape in zip(self.weights,shapes)):
            raise ValueError('Invalid MLP parameters')
        self.metadata = ck

    def predict(self,x):
        x = np.asarray(x,float)
        if x.shape!=(6,) or not np.isfinite(x).all():
            raise ValueError('Six finite features required')
        scores,_ = forward(((x-self.mean)/self.scale)[None],self.weights)
        values = scores[0]
        return dict(color=self.classes[int(values.argmax())],scores=dict(zip(self.classes,values.tolist())),
                    margin=float(np.sort(values)[-1]-np.sort(values)[-2]))
