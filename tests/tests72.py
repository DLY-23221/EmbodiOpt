"""Near-wall scan separation. No SDK, sensor or recorded files required."""
import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"core"),str(root)]
from path6 import TL32, ROT32, MID
from strict32 import Strict32


def fixture(side=-1, gap=False, bright=False):
    # Dense wall and a fan of weak returns joined to it at 25 mm intervals.
    wall = [[x,side*600,h-320,h,1] for x in range(350,2501,20)
            if not (gap and 900 <= x < 1200) for h in range(200,641,20)]
    fan = [[410+21*j,side*(200+i*25),140+j*3,460+j*3,1]
           for j in range(14) for i in range(16)]
    p = np.array(wall+fan,np.int32)
    rings = np.r_[np.arange(len(wall))%23,np.repeat(np.arange(14),16)]
    intensity = np.full(len(p),30.,np.float32)
    if not bright:
        intensity[len(wall):] = 5.
    rays = dict(ring=rings, intensity=intensity, protected=np.zeros(len(p),bool),
                laser_xyz=(p[:,:3]*.001-TL32)@ROT32.T)
    seed = np.zeros(len(p),bool)
    seed[len(wall)::4] = True
    return p,rays,seed,len(wall)


class TestSeparation(unittest.TestCase):
    def test_end_to_end_does_not_write_free_cells_or_landmarks(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from path6 import N
        p,rays,seed,k=fixture()
        scanner=Strict32(corner_review=True)
        shape=(N,N)
        grid=np.ones(shape,bool)
        landmarks=np.argwhere(grid)-MID
        def segment(points,rays,**kwargs):
            return seed.copy(),dict(source="ring")
        with patch("range64.segment", side_effect=segment):
            for i in range(1,11):
                world=SimpleNamespace(diag=dict(plane=[0,0,-.32],_place47=landmarks),
                                      twist=(0.,0.,0.),floor=grid,scan64=rays)
                scanner.observe(world,p,i,i*.1,i*100000000)
        diag=world.diag["evidence19"]
        split=diag["range64"]["near72"]
        self.assertGreater(split["separated"],60)
        self.assertTrue(grid.all())
        self.assertFalse(world.floor[tuple((np.asarray(split["cells"])+MID).T)].any())
        self.assertTrue(set(map(tuple,world.diag["_place47"])).isdisjoint(map(tuple,split["cells"])))
        self.assertTrue(world.occupied[MID+16,MID-12])
        self.assertTrue(all(c["count"]>=10 and c["points"]>=100 for c in diag["clusters"]
                            if c["decision"]=="CONFIRMED"))

    def split(self,p,rays,seed):
        from near72 import separate
        from geometry42 import basis
        data={}
        mask=separate(p,rays,basis([0,0,-.32]),seed,data)
        return mask

    def test_detach_on_either_side(self):
        for side in (-1,1):
            p,rays,seed,k=fixture(side)
            new=self.split(p,rays,seed)
            self.assertGreater(new.sum(),60)
            self.assertFalse(new[:k].any())
            self.assertFalse(new[seed].any())

    def test_no_inference_across_missing_wall_or_without_evidence(self):
        for kw in (dict(gap=True),dict(bright=True)):
            p,rays,seed,k=fixture(**kw)
            self.assertFalse(self.split(p,rays,seed).any())
        p,rays,seed,k=fixture()
        self.assertFalse(self.split(p,rays,np.zeros_like(seed)).any())
        self.assertFalse(self.split(p,None,seed).any())
        self.assertFalse(self.split(p,dict(rays,ring=np.zeros(len(p))),seed).any())
        rays.pop("intensity")
        self.assertFalse(self.split(p,rays,seed).any())

    def test_protected_mixed_drop_and_upright_support(self):
        p,rays,seed,k=fixture()
        rays["protected"][k+1] = True
        p[k+2,4] = -1
        p[k+32:k+48,:2] = [500,-250]
        p[k+32:k+48,3] = np.arange(250,570,20)
        p[k+32:k+48,2] = p[k+32:k+48,3]-320
        new = self.split(p,rays,seed)
        self.assertTrue(new.any())
        self.assertFalse(new[k+1:k+3].any())
        self.assertFalse(new[k+32:k+48].any())

    def test_low_reflectivity_handle_and_shelf(self):
        for shelf in (False, True):
            p,rays,seed,k = fixture()
            x,z = np.meshgrid(np.arange(440,580,4), np.arange(435,466,5))
            y = np.full_like(x,-310)
            if shelf:
                y -= 2*(z-435)
                z[:] = 450
            obj = np.c_[x.ravel(),y.ravel(),z.ravel()-320,z.ravel(),np.ones(x.size)].astype('i')
            p = np.vstack((p,obj))
            rays.update(laser_xyz=(p[:,:3]*.001-TL32)@ROT32.T,
                        ring=np.r_[rays['ring'],np.tile(np.arange(x.shape[1]),x.shape[0])],
                        intensity=np.r_[rays['intensity'],np.full(len(obj),4)],
                        protected=np.zeros(len(p),bool))
            mask=self.split(p,rays,np.r_[seed,np.zeros(len(obj),bool)])
            self.assertTrue(mask.any())
            self.assertFalse(mask[-len(obj):].any())


def front_fixture():
    # A diffuse range streak connects a compact return at 45 cm to a large
    # irregular object beyond 70 cm. No full-length side wall is visible.
    rng = np.random.default_rng(680)
    rear = rng.integers([700,-125,-30],[840,125,185],size=(2600,3))
    x = rng.integers(395,704,300)
    fan = np.c_[x,(x-277)*rng.normal(0,.075,len(x)),79+(x-277)*rng.normal(0,.07,len(x))]
    xyz = np.vstack((rear,fan)).astype(np.int32)
    p = np.c_[xyz,xyz[:,2]+320,np.ones(len(xyz),np.int32)]
    rays = dict(ring=np.arange(len(p))%32, protected=np.zeros(len(p),bool),
                laser_xyz=(p[:,:3]*.001-TL32)@ROT32.T)
    return p,rays,len(rear)


class FrontSeparation(unittest.TestCase):
    def test_radial_streak_and_crosswise_bar(self):
        from near72 import front_streak
        # A thin stripe with many interleaved ranges in a grazing plane.
        x = np.tile(np.arange(400,750,5),3)
        z = np.repeat([45,52,60],70)
        fan = np.c_[x,x%3-1,z,z+320,np.ones(len(x))]
        y,z = np.meshgrid(np.arange(-60,61,4),np.arange(25,81,5))
        bar = np.c_[np.full(y.size,450),y.ravel(),z.ravel(),z.ravel()+320,np.ones(y.size)]
        for p in (fan, np.vstack([fan,bar])):
            p = p.astype(np.int32)
            rays = dict(laser_xyz=(p[:,:3]*.001-TL32)@ROT32.T,
                        protected=np.zeros(len(p),bool))
            split = front_streak(p,rays)
            if len(p)==len(fan):
                self.assertGreater(split[(x>=425)&(x<475)].sum(),10)
            else:
                self.assertFalse(split[len(fan):].any())

    def test_front_streak_cannot_borrow_bulk_confirmation(self):
        p,rays,k = front_fixture()
        baseline = Strict32(filter_body=True,corner_review=True)
        baseline.front73 = False
        sensor = Strict32(filter_body=True,corner_review=True)
        for i in range(1,11):
            old,_,_ = baseline.scan(p,i,i*.1,i*10**8,(0.,0.,0.),[0,0,-.32],rays=rays)
            occ,_,audit = sensor.scan(p,i,i*.1,i*10**8,(0.,0.,0.),[0,0,-.32],rays=rays)
        self.assertTrue(old[MID+9,MID])
        self.assertTrue(occ[MID+15,MID])
        self.assertFalse(occ[MID+9,MID])
        self.assertIn([9,0],audit["range64"]["EDGE_UNCERTAIN"])
        self.assertGreater(audit["range64"]["front73"]["separated"],0)

    def test_post_and_protected_returns_in_front_fan_survive(self):
        from near72 import front_streak
        p,rays,k = front_fixture()
        p[k:k+60,:2] = [450,0]
        p[k:k+60,3] = np.arange(210,510,5)
        p[k:k+60,2] = p[k:k+60,3]-320
        rays["laser_xyz"] = (p[:,:3]*.001-TL32)@ROT32.T
        rays["protected"][k+60:k+80] = True
        p[k+80:k+90,4] = -1
        mask = front_streak(p,rays)
        self.assertTrue(mask.any())
        self.assertFalse(mask[:k+90].any())

    def test_real_front_face_no_streak(self):
        from near72 import front_streak
        p,rays,k = front_fixture()
        p[k:,0] = 450
        rays["laser_xyz"] = (p[:,:3]*.001-TL32)@ROT32.T
        self.assertFalse(front_streak(p,rays).any())
        self.assertFalse(front_streak(p,{}).any())


if __name__=="__main__":
    unittest.main()
