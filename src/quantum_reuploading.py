import copy, os, random, time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

SEEDS=[42,100,2026]; LAYERS=[2,3,4]
METRICS_PATH="results/metrics/quantum_reuploading.csv"; PRED_DIR="results/predictions"; FIG_DIR="figures"
COLS=["model_name","model_type","encoding","qubits","num_features","layers","trainable_params","circuit_depth","two_qubit_gates","train_time_sec","seed","val_f1","test_acc","test_f1","test_roc_auc"]
def seed_all(s): random.seed(s);np.random.seed(s);torch.manual_seed(s)
def specs(v):
    if isinstance(v,list):v=v[0]
    r=v.get("resources") if isinstance(v,dict) else getattr(v,"resources",None)
    if r is None:return 0,0
    n=0
    gate_sizes=getattr(r,"gate_sizes",None)
    if gate_sizes is not None:
        try:n=sum(int(count) for size,count in gate_sizes.items() if int(size)==2)
        except (TypeError,ValueError):n=0
    ops=getattr(r,"operations",{})
    if n==0 and isinstance(ops,dict):
        for op,c in ops.items():
            name=getattr(op,"name",str(op));nw=getattr(op,"num_wires",None)
            if nw==2 or name in {"CNOT","CZ","SWAP","Toffoli"}:n+=int(c)
    return int(getattr(r,"depth",0)),n

def run(seed,l,Xtr,ytr,Xva,yva,Xte,yte,epochs=25,batch=64,lr=.02):
    seed_all(seed); dev=qml.device("default.qubit",wires=4)
    w=torch.nn.Parameter(torch.randn((l,4,3),dtype=torch.float32)*.1)
    scale=torch.nn.Parameter(torch.tensor(2.0,dtype=torch.float32))
    bias=torch.nn.Parameter(torch.tensor(0.0,dtype=torch.float32))
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def circuit(x,w):
        for block in range(l):
            for q in range(4):
                qml.RY(x[..., (block*3+q)%8],wires=q)
                qml.RZ(x[..., (block*3+q+4)%8],wires=q)
            qml.StronglyEntanglingLayers(w[block:block+1],wires=range(4))
        return qml.expval(qml.PauliZ(0))
    opt=torch.optim.Adam([w,scale,bias],lr=lr); loss_fn=torch.nn.BCEWithLogitsLoss()
    Xtr=torch.tensor(Xtr,dtype=torch.float32);ytr=torch.tensor(ytr,dtype=torch.float32);Xva=torch.tensor(Xva,dtype=torch.float32);Xte=torch.tensor(Xte,dtype=torch.float32)
    best=-1.;best_checkpoint=None;t0=time.perf_counter()
    for _ in range(epochs):
        perm=torch.randperm(len(Xtr))
        for s in range(0,len(Xtr),batch):
            idx=perm[s:s+batch];opt.zero_grad();loss=loss_fn(scale*circuit(Xtr[idx],w)+bias,ytr[idx]);loss.backward();opt.step()
        with torch.no_grad():vp=torch.sigmoid(scale*circuit(Xva,w)+bias).numpy()
        vf=f1_score(yva,(vp>=.5).astype(int),average="macro")
        if vf>best:best=vf;best_checkpoint=(copy.deepcopy(w.detach()),copy.deepcopy(scale.detach()),copy.deepcopy(bias.detach()))
    elapsed=time.perf_counter()-t0
    bw,bw_scale,bw_bias=best_checkpoint
    with torch.no_grad():tp=torch.sigmoid(bw_scale*circuit(Xte,bw)+bw_bias).numpy()
    pred=(tp>=.5).astype(int);name="quantum_reuploading"
    np.save(f"{PRED_DIR}/{name}_L{l}_seed{seed}.npy",tp.astype(np.float64))
    decomposed=qml.transforms.decompose(circuit,gate_set={"RX","RY","RZ","CNOT"})
    depth,cnot=specs(qml.specs(decomposed,level="device")(torch.zeros(1,11,dtype=torch.float32),w))
    print(f"[Reuploading] decomposed L={l}: depth={depth}, two_qubit_gates={cnot}")
    fig,_=qml.draw_mpl(circuit)(torch.zeros(11,dtype=torch.float32),w);fig.savefig(f"{FIG_DIR}/circuit_{name}.png",dpi=300,bbox_inches="tight");plt.close(fig)
    return {"model_name":name,"model_type":"quantum","encoding":"angle_reuploading","qubits":4,"num_features":8,"layers":l,"trainable_params":w.numel()+2,"circuit_depth":depth,"two_qubit_gates":cnot,"train_time_sec":round(elapsed,4),"seed":seed,"val_f1":round(best,4),"test_acc":round(accuracy_score(yte,pred),4),"test_f1":round(f1_score(yte,pred,average="macro"),4),"test_roc_auc":round(roc_auc_score(yte,tp),4)}
def main():
    os.makedirs(PRED_DIR,exist_ok=True);os.makedirs("results/metrics",exist_ok=True);os.makedirs(FIG_DIR,exist_ok=True)
    d=np.load("data/processed/data_splits.npz",allow_pickle=True);idx=d["top8_idx"];Xtr=d["X_train_ang"][:,idx];Xva=d["X_val_ang"][:,idx];Xte=d["X_test_ang"][:,idx];ytr=d["y_train"];yva=d["y_val"];yte=d["y_test"]
    rows=[]
    for l in LAYERS:
        for s in SEEDS:
            r=run(s,l,Xtr,ytr,Xva,yva,Xte,yte);rows.append(r);print(f"[Reuploading] L={l} seed={s}: val_f1={r['val_f1']:.4f}, test_f1={r['test_f1']:.4f}")
    pd.DataFrame(rows,columns=COLS).to_csv(METRICS_PATH,index=False);print(f"Saved metrics to {METRICS_PATH}")
if __name__=="__main__":main()
