"""Official ADM metrics with explicit shared assets and a strict sample count."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import tensorflow.compat.v1 as tf
import adm_evaluator as adm


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference', required=True)
    p.add_argument('--samples', required=True)
    p.add_argument('--inception', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--expected-samples', type=int, default=50000)
    a = p.parse_args()
    tf.disable_eager_execution()
    adm.INCEPTION_V3_PATH = str(Path(a.inception).resolve())
    if not Path(adm.INCEPTION_V3_PATH).is_file():
        raise FileNotFoundError(adm.INCEPTION_V3_PATH)
    with adm.open_npz_array(a.samples, 'arr_0') as reader:
        # Reading one bounded batch also checks that the image archive is readable.
        first = next(iter(reader.read_batches(8)))
        if first.dtype != np.uint8 or first.shape[1:] != (256, 256, 3):
            raise ValueError('Expected uint8 ImageNet256 samples')
    config = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=16,
                           inter_op_parallelism_threads=2, device_count={'GPU': 0})
    started = time.monotonic()
    with tf.Session(config=config) as session:
        evaluator = adm.Evaluator(session)
        evaluator.warmup()
        print('Computing reference activations', flush=True)
        reference = evaluator.read_activations(a.reference)
        ref_stats = evaluator.read_statistics(a.reference, reference)
        print('Computing sample activations', flush=True)
        samples = evaluator.read_activations(a.samples)
        if len(samples[0]) != a.expected_samples:
            raise ValueError(f'Expected {a.expected_samples} images, found {len(samples[0])}')
        stats = evaluator.read_statistics(a.samples, samples)
        scores = dict(num_samples=len(samples[0]), reference_images_for_precision_recall=len(reference[0]),
                      inception_score=float(evaluator.compute_inception_score(samples[0])),
                      fid=float(stats[0].frechet_distance(ref_stats[0])),
                      sfid=float(stats[1].frechet_distance(ref_stats[1])))
        scores['precision'], scores['recall'] = evaluator.compute_prec_recall(reference[0], samples[0])
    if not all(np.isfinite(scores[k]) for k in ('inception_score', 'fid', 'sfid', 'precision', 'recall')):
        raise FloatingPointError('Nonfinite ADM metrics')
    scores.update(elapsed_seconds=time.monotonic() - started, reference=str(Path(a.reference).resolve()),
                  samples=str(Path(a.samples).resolve()), evaluator='OpenAI ADM', tensorflow=tf.__version__)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(scores, indent=2) + '\n')
    temp.replace(out)
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == '__main__':
    main()
