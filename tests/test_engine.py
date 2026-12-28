import unittest
import sqlite3
from pathlib import Path
import engine
import numpy as np
from datasets import parse, validate, fingerprint


class BenchmarkTests(unittest.TestCase):
    def test_metrics(self):
        r = engine.metrics(np.array([1,1,2]), np.array([1,2,2]), np.array([0,1,1]))
        self.assertEqual(r['accuracy'], 2/3)
        self.assertEqual(r['recall'], .75)
        self.assertEqual(r['confusion'][1][2], 1)
        self.assertEqual(r['slices'][-1]['count'], 0)

    def test_hog(self):
        images = np.stack([np.zeros((8,8)), np.tile(np.arange(8), (8,1))])
        a = engine.features(images, 'hog')
        self.assertEqual(a.shape, (2,324))
        self.assertTrue(np.isfinite(a).all())
        self.assertFalse(a[0].any())
        self.assertEqual(np.count_nonzero(a[1]), 36)
        np.testing.assert_allclose(a[1].reshape(9,36)[:, :4], .5, atol=1e-6)

    def test_reference_and_cache(self):
        with sqlite3.connect(':memory:') as db:
            db.execute('CREATE TABLE cache(id PRIMARY KEY,digest,body)')
            for name, errors in [('optdigits', [191,38,61]), ('semeion', [59,33,18])]:
                data = parse(Path(f'data/{name}.json').read_bytes())
                meta, _ = validate(data)
                cfg = dict(dataset=meta['id'], methods=list(engine.METHODS), seed=42, percent=100, passes=1, fresh=False)
                def run():
                    return engine.execute(db,meta,data,cfg,lambda *a:None,lambda:None)
                a = run()
                self.assertEqual([m['errors'] for m in a['models'].values()], errors)
                b = run()
                self.assertEqual(sum(s['status']=='hit' for s in b['stages']), 8)
                cfg['fresh'] = True
                c = run()
                for k, model in a['models'].items():
                    for other in [b,c]:
                        self.assertEqual(model['predictions'], other['models'][k]['predictions'])
                        self.assertEqual(model['model'], other['models'][k]['model'])
                    self.assertEqual(sum(map(sum, model['confusion'])), meta['test'])
                cfg.update(fresh=False, percent=60)
                d = run()
                self.assertEqual(sum(s['status']=='hit' for s in d['stages']), 2)
                db.execute('UPDATE cache SET body=?', (b'corrupt',))
                self.assertEqual(sum(s['status']=='repaired' for s in run()['stages']), 8)

    def test_leakage(self):
        data = parse(Path('data/semeion.json').read_bytes())
        data['test'][0] = data['train'][0]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate(data)

    def test_selection(self):
        y = np.arange(100) % 10
        a = engine.subset(y, 40, 12)
        np.testing.assert_array_equal(np.bincount(y[a]), [4]*10)
        np.testing.assert_array_equal(a, engine.subset(y, 40, 12))
        self.assertFalse(np.array_equal(a, engine.subset(y, 40, 13)))
