"""Official ADM metrics in a separate CPU TensorFlow environment."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import tensorflow.compat.v1 as tf
import adm_evaluator as adm

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--samples',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();tf.disable_eager_execution()
    adm.INCEPTION_V3_PATH=str(Path(__file__).parent/'classify_image_graph_def.pb')
    config=tf.ConfigProto(allow_soft_placement=True,intra_op_parallelism_threads=16,inter_op_parallelism_threads=2,device_count={'GPU':0})
    started=time.time()
    with tf.Session(config=config) as session:
        e=adm.Evaluator(session);e.warmup()
        print('Computing reference activations',flush=True);ref=e.read_activations(a.reference)
        ref_stats=e.read_statistics(a.reference,ref)
        print('Computing sample activations',flush=True);samples=e.read_activations(a.samples)
        sample_stats=e.read_statistics(a.samples,samples)
        scores=dict(num_samples=len(samples[0]),reference_images_for_precision_recall=len(ref[0]),
            inception_score=e.compute_inception_score(samples[0]),
            fid=sample_stats[0].frechet_distance(ref_stats[0]),sfid=sample_stats[1].frechet_distance(ref_stats[1]))
        scores['precision'],scores['recall']=e.compute_prec_recall(ref[0],samples[0])
    if not all(np.isfinite(scores[k]) for k in ['inception_score','fid','sfid','precision','recall']):
        raise FloatingPointError('Nonfinite evaluation metrics')
    scores.update(elapsed_seconds=time.time()-started,reference=str(Path(a.reference).resolve()),samples=str(Path(a.samples).resolve()),evaluator='OpenAI ADM',tensorflow=tf.__version__)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(scores,indent=2)+'\n');tmp.replace(out)
    print(json.dumps(scores,indent=2),flush=True)

if __name__=='__main__':main()
