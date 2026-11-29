import sqlite3
import tempfile
from pathlib import Path
import unittest
from integration.spatial import SpatialStore, project

K = [500,0,0,0,500,0,320,240,1]
IDENTITY = [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]

class SpatialTests(unittest.TestCase):
    def test_native_projection_rotation_and_validation(self):
        self.assertEqual(project(320,240,2,K,IDENTITY),[0,0,-2])
        rotated = [0,0,-1,0,0,1,0,0,1,0,0,0,3,4,5,1]
        self.assertEqual(project(320,240,2,K,rotated),[1,4,5])
        for depth in [0,-1,float('nan')]:
            with self.assertRaises(ValueError): project(320,240,depth,K,IDENTITY)
        with self.assertRaises(ValueError): project(320,240,1,[0]*9,IDENTITY)
        with self.assertRaises(ValueError): project(320,240,1,K,[1]*15)
        with self.assertRaises(ValueError): project(320,240,1,K,[float('nan')]*16)

    def test_native_database_upsert_persistence_and_identity_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'spatial.db'
            store = SpatialStore(path)
            try:
                store.remember('s','category:keys','keys',None,[1,2,3],.8,10)
                store.remember('s','category:keys','keys',None,[4,5,6],.9,11)
                store.remember('s','personal:mine','keys','mine',[7,8,9],.95,12)
                self.assertIsNone(store.seen('different','category:keys'))
                self.assertIsNone(store.seen('s','personal:other'))
                self.assertEqual(store.seen('s','category:keys'),11)
            finally: store.close()
            reopened = SpatialStore(path)
            try: self.assertEqual(reopened.seen('s','personal:mine'),12)
            finally: reopened.close()
            with sqlite3.connect(path) as db:
                rows = db.execute('SELECT object_type, personalized_id,x,y,z,confidence FROM objects ORDER BY id').fetchall()
                self.assertEqual(rows,[('GENERAL',None,4.,5.,6.,.9),('PERSONALIZED','mine',7.,8.,9.,.95)])
            with self.assertRaises(ValueError): reopened.seen('s','personal:mine')

    def test_failed_write_rolls_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'spatial.db'
            store = SpatialStore(path)
            try:
                with sqlite3.connect(path) as db:
                    db.execute("CREATE TRIGGER reject_sighting BEFORE INSERT ON companion_sightings BEGIN SELECT RAISE(ABORT, 'test failure'); END")
                with self.assertRaises(ValueError):
                    store.remember('s','category:keys','keys',None,[1,2,3],.8,10)
                self.assertIsNone(store.seen('s','category:keys'))
                with sqlite3.connect(path) as db:
                    self.assertEqual(db.execute('SELECT count(*) FROM objects').fetchone()[0],0)
                    db.execute('DROP TRIGGER reject_sighting')
                store.remember('s','category:keys','keys',None,[1,2,3],.8,11)
                self.assertEqual(store.seen('s','category:keys'),11)
            finally: store.close()
