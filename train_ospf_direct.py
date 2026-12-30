"""Train a provisional direct OSPF Random Forest from user-labelled capture conditions."""
from pathlib import Path
import hashlib, json
import joblib, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier
from ospf_direct import FEATURES, WINDOW_SECONDS, extract_ospf, prepare_ospf_features

PARAMETERS={'n_estimators':100,'max_depth':4,'min_samples_leaf':1,'class_weight':'balanced','random_state':42,'n_jobs':1}

def fit_from_features(training):
    x=prepare_ospf_features(training)
    if len(x)!=len(training): raise ValueError('Invalid rows in OSPF training dataset.')
    y=pd.to_numeric(training['Label'],errors='raise')
    if set(y.unique())!={0,1}: raise ValueError('Both normal and compromised capture conditions are required.')
    return RandomForestClassifier(**PARAMETERS).fit(x,y.astype(int))

def build(captures, out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frames=[]; checks=[]; demonstrations=[]
    for filename,label in captures:
        p=Path(filename); data=p.read_bytes();df,stats=extract_ospf(data);x=prepare_ospf_features(df)
        if x.empty: raise ValueError(f'No complete valid OSPF windows in {p.name}.')
        frames.append(x.assign(Label=label))
        checks.append({'file_name':p.name,'capture_sha256':hashlib.sha256(data).hexdigest(),'label':label,'eligible_windows':len(x),'observed_windows':len(df),'packets':stats['packets_total']})
        demonstrations.append((p.name,df,x,label))
    if len({c['capture_sha256'] for c in checks})!=len(checks):raise ValueError('Duplicate capture files supplied.')
    training=pd.concat(frames,ignore_index=True)
    model=fit_from_features(training)
    training.to_csv(out/'OSPF_Direct_Training_Features.csv',index=False,float_format='%.17g')
    profile={'model_status':'Provisional lab prototype; no independent test accuracy. Two capture conditions, not validated attack attribution.',
      'dataset':'User-labelled normal and compromised OSPFv2 capture conditions', 'analysis_unit':'10-second observation window across observed routing traffic',
      'label_mapping':{'0':'Normal capture condition','1':'Anomalous (compromised capture condition)'},'features':FEATURES,'feature_count':len(FEATURES),'window_seconds':WINDOW_SECONDS,
      'training_capture_checks':checks,'training_windows':len(training),'independent_test_performed':False,'scikit_learn_version_training':sklearn.__version__,'parameters':PARAMETERS,
      'input_contract':'IPv4 OSPFv2 PCAP/PCAPNG, or CSV of extracted complete 10-second windows. No TCP flags, router IDs or addresses as model features. Model is fit from aggregate numeric training features when loaded to avoid cross-version pickle incompatibility.',
      'limitation':'A legitimate second router or normal adjacency establishment may also trigger the model. Unseen topology and normal convergence have not been independently validated. Direct route-table changes are not available from these PCAPs; LSA changes alone do not establish hijacking.'}
    (out/'OSPF_Direct_Model_Profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    demo=[]
    for name,df,x,label in demonstrations:
        r=df[['Packet Count','Unique Router Count','Hello Count','DBD Count','LS Request Count','LS Update Count','LS Ack Count','Advertised LSA Count','Complete Window','Extraction Note']].copy()
        r.insert(0,'Capture',name); r['Prediction']='Not classified';r.loc[x.index,'Prediction']=['Normal' if v==0 else 'OSPF anomaly' for v in model.predict(x)];demo.append(r)
    pd.concat(demo,ignore_index=True).to_csv(out/'OSPF_Direct_Training_Demonstration.csv',index=False)
    return model, training, profile, pd.concat(demo,ignore_index=True)

def evaluate_same_lab_positive(model, profile, filename, out):
    """Check only the labelled compromised condition in an unused same-lab capture."""
    path=Path(filename); data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
    if digest in {x['capture_sha256'] for x in profile['training_capture_checks']}:
        raise ValueError('Holdout is a duplicate of a training capture.')
    df,stats=extract_ospf(data); X=prepare_ospf_features(df)
    if X.empty: raise ValueError('No eligible windows in the same-lab holdout.')
    predictions=model.predict(X);positive=int((predictions==1).sum())
    report={'capture':path.name,'capture_sha256':digest,'observed_windows':len(df),'eligible_windows':len(X),'predicted_anomalous_windows':positive,'predicted_normal_windows':len(X)-positive,'positive_window_detection_rate':positive/len(X),'limitation':'Only a compromised-condition same-lab capture was tested. Not independent generalization, overall accuracy, precision, specificity, or individual attack attribution.'}
    table=df[['Complete Window','Extraction Note',*FEATURES]].copy()
    table['Prediction']='Not classified';table.loc[X.index,'Prediction']=['Normal' if v==0 else 'OSPF anomaly' for v in predictions]
    out=Path(out);table.to_csv(out/'OSPF_Direct_Heldout_Check.csv',index=False)
    profile['same_lab_holdout']=report
    (out/'OSPF_Direct_Model_Profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    return report,table

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--normal',nargs='+',required=True);p.add_argument('--attack',nargs='+',required=True);p.add_argument('--out',default='ospf_direct_output');p.add_argument('--same-lab-holdout');args=p.parse_args()
    model,training,profile,demo=build([(f,0) for f in args.normal]+[(f,1) for f in args.attack],args.out)
    print('Training windows:',training.Label.value_counts().sort_index().to_dict()); print(demo.groupby(['Capture','Prediction']).size())
    print('TRAINING DEMONSTRATION ONLY — independent accuracy not measured.')
    if args.same_lab_holdout:
        report,_=evaluate_same_lab_positive(model,profile,args.same_lab_holdout,args.out); print(report)
