"""Post-first-run refinement, registered separately before reserve evaluation."""
import json
import time

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

from .temporal_benchmark import COUNTERS, finish, linear, load_rows
from .temporal_data import RUN


def refine():
    from .features import FeatureCache, TransformerFeatures
    frame = load_rows(include_reserve=True)
    train, reserve = frame.split.eq('train').to_numpy(), frame.split.eq('reserve').to_numpy()
    # Refit all transforms on training only. Two cheap views + timing/repetition.
    vectors, blocks = {}, []
    for field, ngram in [('bag',(1,1)),('sequence',(1,3))]:
        vectorizer = CountVectorizer(ngram_range=ngram)
        vectorizer.fit(frame.loc[train,field])
        blocks.append(vectorizer.transform(frame[field]))
        vectors[field] = vectorizer
    scaler = StandardScaler()
    counter = np.log1p(frame[COUNTERS].to_numpy())
    scaler.fit(counter[train])
    counter = scaler.transform(counter)
    cheap = hstack(blocks+[csr_matrix(counter)]).tocsr()
    linear('refine_cheap_hybrid',frame,cheap,transform={'vectors':vectors,'scaler':scaler},field='hybrid')
    # Matched same-window orderless baseline separates n-gram benefit from window size.
    vector = CountVectorizer()
    vector.fit(frame.loc[train,'sequence'])
    linear('refine_recent_bag',frame,vector.transform(frame.sequence),vector,'sequence')
    selected = json.loads((RUN/'decoder_selection.json').read_text())['selected']
    depth,pooling = selected['depth'],selected['pooling']
    start=time.perf_counter()
    encoder=TransformerFeatures('models/smollm2-135m','decoder','cuda',4,384)
    encoder.tokenizer.truncation_side='left'
    encoder.truncate(depth)
    encoder.all_layers=[]
    values=FeatureCache(RUN/'cache/left384').extract(encoder,'reserve_decoder_history',
              frame.loc[reserve,'history'].tolist(),[depth],[pooling])[depth,pooling]
    # Original feature cache contains every train/val/test row in original order.
    path=next((RUN/'cache/left384').glob('decoder_history_*.npz'))
    with np.load(path) as original:
        old=original[f'd{depth}_{pooling}']
    features=np.empty((len(frame),old.shape[1]),np.float32)
    features[~reserve],features[reserve]=old,values
    linear('refine_decoder_counters',frame,hstack([csr_matrix(features),csr_matrix(counter)]).tocsr(),
           transform={'scaler':scaler},field='decoder_counters')
    # Locked initial models applied to fresh reserve. No threshold changes.
    for name in ['event_sequence','event_counts',selected['name']]:
        spec=joblib.load(RUN/'artifacts'/f'{name}.joblib')
        x=features if name==selected['name'] else spec['transform'].transform(frame[spec['field']])
        p=spec['head'].predict_proba(x)[:,1]
        locked=json.loads((RUN/'measurements'/f'{name}.json').read_text())
        finish('reserve_'+name,frame,p,locked['threshold'],locked['config'],0)
    for name in ['refine_cheap_hybrid','refine_recent_bag','refine_decoder_counters','reserve_event_sequence','reserve_event_counts','reserve_'+selected['name']]:
        path=RUN/'measurements'/f'{name}.json'
        record=json.loads(path.read_text())
        record['refinement']=True
        record['scope']='Exploratory technique chosen after original test; reserve not used for fitting or selection. Initial test scores are reused diagnostics; reserve has only7 anomalous traces.'
        path.write_text(json.dumps(record,indent=2))
    (RUN/'refinement_runtime.json').write_text(json.dumps({'reserve_harvest_and_refinement_wall_s':time.perf_counter()-start}))


if __name__=='__main__':
    refine()
