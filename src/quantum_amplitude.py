import copy, os, random, time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

SEEDS=[42,100,2026]
LAYERS=[2,3,4]
METRICS_PATH="results/metrics/quantum_amplitude.csv"
PRED_DIR="results/predictions"
FIG_DIR="figures"
COLS=["model_name","model_type","encoding","qubits","num_features","layers","trainable_params","circuit_depth","two_qubit_gates","train_time_sec","seed","val_f1","test_acc","test_f1","test_roc_auc"]

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def extract_specs(spec):
    if isinstance(spec,list): spec=spec[0]
    r=spec.get("resources") if isinstance(spec,dict) else getattr(spec,"resources",None)
    if r is None:return 0,0
    gate_count=0
    gate_sizes=getattr(r,"gate_sizes",None)
    if gate_sizes is not None:
        try: gate_count=sum(int(count) for size,count in gate_sizes.items() if int(size)==2)
        except (TypeError,ValueError): gate_count=0
    ops=getattr(r,"operations",{})
    if gate_count==0 and isinstance(ops,dict):
        for op,count in ops.items():
            num_wires=getattr(op,"num_wires",None)
            name=getattr(op,"name",str(op))
            if num_wires==2 or name in {"CNOT","CZ","SWAP","Toffoli"}:gate_count+=int(count)
    return int(getattr(r,"depth",0)),gate_count

def run(seed,layers,Xtr,ytr,Xva,yva,Xte,yte,epochs=25,batch=64,lr=.02):
    set_seed(seed)
    dev=qml.device("default.qubit",wires=4)
    weights=torch.nn.Parameter(torch.randn((layers,4,3),dtype=torch.float32)*.1)
    scale=torch.nn.Parameter(torch.tensor(2.0,dtype=torch.float32))
    bias=torch.nn.Parameter(torch.tensor(0.0,dtype=torch.float32))
    @qml.qnode(dev,interface="torch",diff_method="backprop")
    def circuit(x,w):
        qml.AmplitudeEmbedding(features=x,wires=range(4),pad_with=0.0,normalize=True)
        qml.StronglyEntanglingLayers(w,wires=range(4))
        return qml.expval(qml.PauliZ(0))
    opt=torch.optim.Adam([weights,scale,bias],lr=lr)
    loss_fn=torch.nn.BCEWithLogitsLoss()
    Xtr=torch.tensor(Xtr,dtype=torch.float32); ytr=torch.tensor(ytr,dtype=torch.float32)
    Xva=torch.tensor(Xva,dtype=torch.float32); Xte=torch.tensor(Xte,dtype=torch.float32)
    best=-1.; best_checkpoint=None; t0=time.perf_counter()
    for _ in range(epochs):
        perm=torch.randperm(len(Xtr))
        for s in range(0,len(Xtr),batch):
            idx=perm[s:s+batch]; opt.zero_grad()
            loss=loss_fn(scale*circuit(Xtr[idx],weights)+bias,ytr[idx]); loss.backward(); opt.step()
        with torch.no_grad(): vp=torch.sigmoid(scale*circuit(Xva,weights)+bias).numpy()
        vf=f1_score(yva,(vp>=.5).astype(int),average="macro")
        if vf>best:best=vf;best_checkpoint=(copy.deepcopy(weights.detach()),copy.deepcopy(scale.detach()),copy.deepcopy(bias.detach()))
    elapsed=time.perf_counter()-t0
    best_w,best_scale,best_bias=best_checkpoint
    with torch.no_grad(): tp=torch.sigmoid(best_scale*circuit(Xte,best_w)+best_bias).numpy()
    preds=(tp>=.5).astype(int)
    name="quantum_amplitude"
    np.save(f"{PRED_DIR}/{name}_L{layers}_seed{seed}.npy",tp.astype(np.float64))
    decomposed=qml.transforms.decompose(circuit,gate_set={"RX","RY","RZ","CNOT"})
    spec=qml.specs(decomposed,level="device")(Xva[:1],weights)
    depth,cnot=extract_specs(spec)
    print(f"[Amplitude] decomposed L={layers}: depth={depth}, two_qubit_gates={cnot}")
    fig,_=qml.draw_mpl(circuit)(torch.zeros(11,dtype=torch.float32),weights)
    fig.savefig(f"{FIG_DIR}/circuit_{name}.png",dpi=300,bbox_inches="tight");plt.close(fig)
    return {"model_name":name,"model_type":"quantum","encoding":"amplitude","qubits":4,"num_features":8,"layers":layers,"trainable_params":weights.numel()+2,"circuit_depth":depth,"two_qubit_gates":cnot,"train_time_sec":round(elapsed,4),"seed":seed,"val_f1":round(best,4),"test_acc":round(accuracy_score(yte,preds),4),"test_f1":round(f1_score(yte,preds,average="macro"),4),"test_roc_auc":round(roc_auc_score(yte,tp),4)}

def main():
    os.makedirs(PRED_DIR,exist_ok=True);os.makedirs("results/metrics",exist_ok=True);os.makedirs(FIG_DIR,exist_ok=True)
    d=np.load("data/processed/data_splits.npz",allow_pickle=True)
    idx=d["top8_idx"]
    Xtr=d["X_train_std"][:,idx];Xva=d["X_val_std"][:,idx];Xte=d["X_test_std"][:,idx];ytr=d["y_train"];yva=d["y_val"];yte=d["y_test"]
    rows=[]
    for l in LAYERS:
        for seed in SEEDS:
            r=run(seed,l,Xtr,ytr,Xva,yva,Xte,yte)
            rows.append(r);print(f"[Amplitude] L={l} seed={seed}: val_f1={r['val_f1']:.4f}, test_f1={r['test_f1']:.4f}")
    pd.DataFrame(rows,columns=COLS).to_csv(METRICS_PATH,index=False)
    print(f"Saved metrics to {METRICS_PATH}")

if __name__=="__main__":main()
