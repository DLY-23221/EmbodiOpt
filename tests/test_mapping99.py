"""Offline tests, no DDS participant or motion interface."""
import sys, unittest, tempfile, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ('src','core','scripts')]

class Setup(unittest.TestCase):
    def test_bad_archive(self):
        import setup_glim99
        self.assertFalse(setup_glim99.valid(Path(__file__), '0'*64))
        self.assertTrue(setup_glim99.valid(Path(__file__), hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

class Streams(unittest.TestCase):
    def test_sdk_without_network(self):
        import subprocess
        subprocess.run([sys.executable,'-I','-S', ROOT/'core/capture99.py','check'],check=True)

    def test_separate_packet_and_prefix(self):
        import capture99
        from as2_agent.mapping import sync99
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            with capture99.Recorder(out,'lidar') as rec:
                rec.write(12,b'raw',stamp_ns=44)
                rec.write(13,b'two',stamp_ns=45)
            self.assertEqual((out/'lidar/000000002.cdr').read_bytes(),b'two')
            with (out/'lidar.jsonl').open('ab') as fp:
                fp.write(b'{"seq":3')
            rows,broken=sync99.rows(out,'lidar')
            self.assertTrue(broken)
            self.assertEqual([r['stamp_ns'] for r in rows],[44,45])
            self.assertFalse((out/'camera.jsonl').exists())

    def test_split_and_tick(self):
        from as2_agent.mapping import sync99
        self.assertEqual(sync99.segments([0,100,200,500,600,0,90],155),[(0,3),(3,5),(5,7)])
        self.assertEqual(sync99.segments([],155),[])
        self.assertEqual(sync99.segments([0,100,100],155),[(0,2),(2,3)])
        self.assertEqual(sync99.timing([10,12,14,16],1e-3)['hz'],500)

class Replay(unittest.TestCase):
    def test_indoor_profile_is_separate(self):
        from as2_agent.mapping import replay99
        with tempfile.TemporaryDirectory() as tmp:
            from unittest.mock import patch
            root=Path(tmp)
            template=root/'share/glim/config'
            template.mkdir(parents=True)
            for name,key in [('config','global'),('config_sensors','sensors'),
                             ('config_preprocess','preprocess'),('config_sub_mapping_cpu','sub_mapping'),
                             ('config_global_mapping_cpu','global_mapping')]:
                (template/(name+'.json')).write_text(json.dumps({key:{}}))
            with patch.object(replay99,'ROS',root):
                replay99.config(root/'old',None)
                replay99.config(root/'lab',None,indoor=True)
            def read(mode,key):
                return json.loads((root/mode/('config_'+key+'_cpu.json')).read_text())[key]
            self.assertEqual(read('old','sub_mapping')['max_num_keyframes'],10)
            self.assertEqual(read('lab','sub_mapping')['max_num_keyframes'],8)
            self.assertEqual(read('lab','global_mapping')['submap_voxel_resolution'],.10)
            self.assertFalse(read('lab','global_mapping')['enable_imu'])

    def test_no_unverified_imu(self):
        from as2_agent.mapping import replay99
        with self.assertRaises(ValueError):
            replay99.calibration({'verified':False})
        with self.assertRaises(ValueError):
            replay99.trajectory([[0,0,0,0,0,0,0,1],[0,0,0,0,0,0,0,1]])

class Grid(unittest.TestCase):
    def test_block_overrides_ground_unknown_stays_unknown(self):
        from as2_agent.mapping import occupancy99 as grid
        import numpy as np
        floor={ (0,0):3,(2,0):4,(3,0):1,(4,0):5 }
        occ=np.array([[.04,0.,.4,.02],[.08,0.,1.8,.02],[.12,0.,-.1,.02]])
        cells=grid.project(floor,occ,.02)
        result={tuple(r[:2]):tuple(r[2:]) for r in cells}
        self.assertNotIn((1,0),result)
        self.assertEqual(result[(0,0)],(3,0,0))
        self.assertEqual(result[(2,0)][0],0)
        self.assertGreater(result[(2,0)][2],0)
        self.assertEqual(result[(4,0)][2],0)
        self.assertGreater(result[(6,0)][2],0)

    def test_motion_compensation(self):
        import numpy as np
        from as2_agent.mapping import occupancy99 as grid
        x=np.array([[1,0,0,0,0],[.95,0,0,.05,0],[.9,0,0,.1,0]])
        bent=grid.correct(x,np.eye(3),np.zeros(3),np.eye(3),np.array([.1,0,0]),.1)
        np.testing.assert_allclose(bent,np.tile([1.,0,0],(3,1)),atol=1e-7)

class NearFloor(unittest.TestCase):
    def test_holdout_never_sets_the_offset(self):
        from as2_agent.mapping import near_floor99 as nf
        import numpy as np
        def sample(correction):
            n=len(correction)
            r=np.linspace(.49,.76,n)
            return np.column_stack((np.full(n,5),np.arange(n),r,r+correction,np.full(n,.5)))
        train=sample(np.full(80,.12))
        test=sample(np.full(80,.14))
        offsets=nf.fit(train,test)
        self.assertAlmostEqual(offsets[5]['offset_m'],.12)
        self.assertFalse(nf.fit(train,sample(np.full(80,.28))))
        self.assertFalse(nf.fit(np.repeat(train[:1],80,axis=0),test))
        self.assertFalse(nf.fit(sample(np.tile([.08,.19],40)),test))
        self.assertFalse(nf.fit(train[:20],test))

    def test_do_not_extrapolate(self):
        from as2_agent.mapping import near_floor99 as nf
        import numpy as np
        valid,delta=nf.lookup(np.array([2,2,3,2]),np.array([.6,.3,.6,1.2]),
                              {2:dict(offset_m=.12,min_m=.5,max_m=.8)})
        np.testing.assert_array_equal(valid,[True,False,False,False])
        np.testing.assert_allclose(delta,[.12,0,0,0])

class SurfaceReview(unittest.TestCase):
    def test_door_jamb_edges_preserved_including_negative_indices(self):
        import numpy as np
        from as2_agent.mapping import surface99
        walls=[[.01,side,.35,.02] for side in (-.39,.39)]
        r=surface99.Review(np.array(walls+[[.01,-.39,.09,.02],[.01,.39,.09,.02]]))
        raw=np.zeros((1,40),np.int8)
        raw[0,[0,-1]]=100
        candidate,_,structure,_=surface99.project(r,raw,np.array([0,-20]))
        np.testing.assert_array_equal(candidate,raw)
        np.testing.assert_array_equal(structure,raw)

    def test_mismatched_time_is_rejected(self):
        from as2_agent.mapping import surface99
        import numpy as np
        data=dict(stamp=np.array([1.,1.1]),rotations=np.tile(np.eye(3),(2,1,1)),
                  origins=np.zeros((2,3)),body_xy_yaw=np.zeros((2,3)))
        with self.assertRaisesRegex(ValueError,'轨迹与采集'):
            surface99.evaluate(None,[dict(stamp_ns=2_000_000_000)],data,self.build())

    def build(self, extra=()):
        from as2_agent.mapping import surface99
        import numpy as np
        # Exercise the 9 cm voxel in maps recorded with the legacy threshold.
        return surface99.Review(np.array([[.01,.01,.09,.02], *extra],float),low_min=.06)

    def frame(self,review,x,*,hit=False,through=True,ground=True):
        import numpy as np
        # End the ray on the floor after it passes through (1,1,9) cm.
        origin=np.array([x,.01,.39])
        points=[]
        if through:
            points.extend([[.01+(.01-x)*.09/.30,.01,0.]]*20)
        if ground:
            points.extend([[.01,.01,0.]]*20)
        if hit:
            points.append([.01,.01,.09])
        xyz=np.array(points)
        review.observe(xyz,np.broadcast_to(origin,xyz.shape),xyz[:,2])

    def test_independent_ground_and_later_rays(self):
        r=self.build()
        self.frame(r,-.5,hit=True)
        for _ in range(10):self.frame(r,-2.)
        self.assertEqual(r.masks()['recovered'].sum(),0)
        self.frame(r,-2.3)
        self.assertTrue(r.masks()['recovered'][0])
        self.frame(r,-.6,hit=True)
        self.assertFalse(r.masks()['recovered'][0])
        self.assertTrue(r.masks()['conflict'][0])

    def test_no_clear_on_missing_ground_wrong_height_or_same_scan_hit(self):
        for args in (dict(ground=False),dict(through=False),dict(hit=True)):
            r=self.build()
            self.frame(r,-.5,hit=True)
            for x in (-2.,-2.2,-2.4):self.frame(r,x,**args)
            self.assertFalse(r.masks()['recovered'][0])

    def test_wall_post_drop_and_unchecked_layers_are_preserved(self):
        for z in (.21,.89,-.07,-.23,.17):
            r=self.build([[.01,.01,z,.02]])
            self.frame(r,-.5,hit=True)
            for x in (-2.,-2.2,-2.4):self.frame(r,x)
            self.assertFalse(r.masks()['recovered'].any())

    def test_negative_cells_and_off_axis_hit(self):
        from as2_agent.mapping import surface99
        import numpy as np
        r=surface99.Review(np.array([[-.01,.01,.09,.02],[.01,.01,.41,.02]]))
        for x in (-1.2,-2.,-2.2,-2.4):
            self.frame(r,x,hit=(x==-1.2))
        self.assertFalse(r.masks()['recovered'].any())
        r=self.build()
        self.frame(r,-1.2,hit=True)
        for x in (-2.,-2.2,-2.4):self.frame(r,x)
        self.assertFalse(r.masks()['recovered'][0])

    def test_sensor_fixed_returns_do_not_delete_live_occupancy(self):
        from as2_agent.mapping import surface99
        import numpy as np
        r=self.build()
        for x in (-2.,-2.2,-2.4):self.frame(r,x)
        self.frame(r,-.5,hit=True)
        for _ in range(8):
            r.sensor_hits(np.array([[.51,.01,-.30]]),np.array([[.01,.01,.09]]))
        self.assertFalse(r.masks()['transient'][0])
        for x in (1.,2.,3.,4.):
            r.sensor_hits(np.array([[.51,.01,-.30]]),np.array([[x+.01,.01,.09]]))
        self.assertTrue(r.masks()['transient'][0])
        raw=np.array([[100]],dtype=np.int8)
        candidate,pending,structure,transient=surface99.project(r,raw,np.array([0,0]))
        self.assertTrue(pending[0,0] and transient[0,0])
        self.assertEqual((raw[0,0],candidate[0,0],structure[0,0]),(100,100,0))
        r.veto[0]=True
        self.assertFalse(r.masks()['transient'][0])

    def test_structural_map_no_late_rays_and_no_repeat(self):
        from as2_agent.mapping import surface99
        import numpy as np
        r=self.build()
        for x in (-2.,-2.2,-2.4):self.frame(r,x)
        self.frame(r,-.5,hit=True)
        raw=np.array([[100,-1],[0,100]],dtype=np.int8)
        candidate,pending,structure,transient=surface99.project(r,raw,np.array([0,0]))
        np.testing.assert_array_equal(candidate,raw)
        np.testing.assert_array_equal(structure,raw)
        self.assertFalse(transient.any())

class Validation(unittest.TestCase):
    def test_candidate_never_authorizes(self):
        from as2_agent.mapping import validate99
        from as2_agent.inspection import semantic85 as sem
        from place47 import atomic
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            atomic(root/'current.npz',np.array([[0,0,2,0,0],[1,1,2,0,0]],np.int32))
            snap=sem._Snapshot(root)
            (root/'mapping.json').write_text(json.dumps(dict(revision=snap.revision,candidate_only=True)))
            result=validate99.validate(root,None,None)
            self.assertFalse(result['live'])
            self.assertIn('EXT-C',result['missing_regions'])
            self.assertIn('MEETING-L',result['missing_stations'])
            self.assertEqual(result['location']['reason'],'NO_MEASUREMENTS')
            (root/'mapping.json').write_text(json.dumps(dict(revision='0'*64,candidate_only=True)))
            with self.assertRaises(ValueError):
                validate99.validate(root,None,None)

    def test_gap_kept(self):
        from as2_agent.mapping import replay99
        data=[dict(publisher=1,frame='hesai_lidar',seq=n+1) for n in range(44)]
        checks={'segments':[[1,22],[23,44]]}
        with self.assertRaises(ValueError):
            replay99.selection(data,checks,None)
        self.assertEqual(replay99.selection(data,checks,2)[0]['seq'],23)
        data[42]['publisher']=3
        with self.assertRaises(ValueError):
            replay99.selection(data,checks,2)

    def test_doorway_unknown(self):
        from as2_agent.mapping import validate99
        import numpy as np
        door=np.array([[.2,.5],[.8,.5]])
        grid=np.zeros((50,50),np.int8)
        self.assertGreater(min(validate99.widths(door,grid,np.array([0,0]))),.55)
        grid[:,:] = -1
        self.assertEqual(max(validate99.widths(door,grid,np.array([0,0]))),0)

class Diagnosis(unittest.TestCase):
    def test_gyro_offset_and_rate(self):
        import numpy as np
        from as2_agent.mapping import sync99
        from as2_agent.mapping import replay99
        from capture99 import Recorder
        from scipy.spatial.transform import Rotation
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            with Recorder(out,'imu') as imu:
                for tick in range(10000,16700,2):
                    # Same changing yaw rate, IMU clock reads 0.8 s behind LiDAR.
                    t=tick*.001+.8
                    imu.write(int(t*1e9),tick=tick,source_ns=tick*1000000,publisher=8,
                              gyro=[0,0,.6*np.cos(t*3)],accel=[0,0,9.81])
                    if tick==11300:
                        imu.write(int(t*1e9)+200000,tick=tick,source_ns=tick*1000000+200000,publisher=8,
                                  gyro=[0,0,.6*np.cos(t*3)],accel=[0,0,9.81])
            with Recorder(out,'lidar') as lidar:
                for t in np.arange(11.,17.,.1):
                    lidar.write(int((t+.1)*1e9),stamp_ns=round(t*1e9),publisher=1,frame='hesai_lidar')
            t=np.arange(11.,17.,.1)
            r=Rotation.from_euler('z',.2*np.sin(t*3))
            tr=np.column_stack([t,np.zeros((len(t),3)),r.as_quat()])
            result=replay99.compare_gyro(out,tr)
            self.assertFalse(result['verified'])
            self.assertAlmostEqual(result['tick_to_lidar_seconds'],.80,delta=.006)
            rows,_=sync99.rows(out,'lidar')
            with self.assertRaises(ValueError):
                replay99.inertial_data(out,(None,0),rows)
            self.assertGreater(len(replay99.inertial_data(out,(None,.8),rows)),2900)

    def test_depth_edge_alignment(self):
        from as2_agent.mapping import sync99
        import numpy as np
        img=np.zeros((180,320,3),np.uint8)
        img[:,160:]=255
        uv=np.column_stack((np.full(120,159),np.arange(30,150)))
        self.assertLess(sync99.edge_residual(img,uv),1.1)
        self.assertGreater(sync99.edge_residual(img,uv+[20,0]),15)

    def test_outside_interval(self):
        from as2_agent.mapping import occupancy99
        import numpy as np
        with self.assertRaises(ValueError):
            occupancy99.correct(np.array([[0,0,1,.1]]),np.eye(3),np.zeros(3),np.eye(3),np.zeros(3),.04)

class Operations(unittest.TestCase):
    def test_recording_and_worker_failure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from as2_agent.mapping import mapping99
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'session.json').write_text('{"status":"RECORDING"}')
            with self.assertRaises(ValueError):
                mapping99.session(p)
            proc=Mock()
            proc.poll.return_value=1
            self.assertEqual(mapping99.monitor(SimpleNamespace(no_preview=True),p,{'imu':proc}),
                             'WORKER_EXIT_imu')

    def test_release_on_camera_timeout(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        from as2_agent.mapping import mapping99
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            proc=Mock()
            proc.poll.return_value=None
            with patch.object(mapping99.time,'monotonic',side_effect=[0,21]):
                status=mapping99.monitor(SimpleNamespace(no_preview=True),p,{'camera':proc})
            self.assertIn('NO_INPUT',status)
            self.assertIn('camera',status)

    def test_alignment_respects_imu_gap(self):
        from capture99 import Recorder
        from as2_agent.mapping import replay99
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            with Recorder(out,'imu') as imu:
                for tick in range(0,2000,2):
                    if 500<tick<850:
                        continue
                    imu.write(tick*1000000,tick=tick,publisher=1,accel=[0,0,9.81],gyro=[0,0,0])
            with self.assertRaises(ValueError):
                replay99.inertial_data(out,(None,0),[{'stamp_ns':100000000},{'stamp_ns':1500000000}])

class SensorContinuity(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)

    def write_imu(self,change=None):
        from capture99 import Recorder
        with Recorder(self.out,'imu') as stream:
            for i in range(1000):
                row=dict(tick=i,publisher=1,source_ns=i*1000000,accel=[0,0,9.81],
                         gyro=[0,0,.25 if i>600 else 0],quat=[1,0,0,0],rpy=[0,0,0],q=[0])
                stream.write(i*1000000,**row)
                if i==250:
                    row.update(q=[1],source_ns=i*1000000+300000)
                    row.update(change or {})
                    stream.write(i*1000000+300000,**row)

    def test_duplicate_imu_does_not_erase_joint_update_or_break_audit(self):
        from as2_agent.mapping import sync99
        self.write_imu()
        r=sync99.audit(self.out)
        self.assertNotIn('IMU_RATE_OR_GAP',r['warnings'])
        self.assertEqual(r['imu']['repeated_samples'],1)
        self.assertEqual(r['imu']['tick_ms_assumed']['count'],1000)
        self.assertEqual(sync99.rows(self.out,'imu')[0][251]['q'],[1])

    def test_duplicate_imu_replay(self):
        from as2_agent.mapping import replay99
        self.write_imu()
        result=replay99.inertial_data(self.out,(None,0),[{'stamp_ns':100000000},{'stamp_ns':500000000}])
        self.assertTrue(all(a[0]<b[0] for a,b in zip(result,result[1:])))
        self.assertGreater(len(result),490)

    def test_tick_conflict_is_not_a_duplicate(self):
        from as2_agent.mapping import sync99
        from as2_agent.mapping import replay99
        self.write_imu({'gyro':[1.,0.,0.]})
        self.assertIn('IMU_TICK_CONFLICT',sync99.audit(self.out)['warnings'])
        with self.assertRaises(ValueError):
            replay99.inertial_data(self.out,(None,0),[{'stamp_ns':100000000},{'stamp_ns':500000000}])

    def test_real_clock_reset_is_not_sorted(self):
        from as2_agent.mapping import replay99
        self.write_imu({'tick':2})
        with self.assertRaises(ValueError):
            replay99.inertial_data(self.out,(None,0),[{'stamp_ns':100000000},{'stamp_ns':500000000}])

    def test_drop_partial_sweeps_only(self):
        from as2_agent.mapping import replay99
        self.write_imu()
        scans=[dict(seq=i+1,stamp_ns=i*100000000,span_s=.0998) for i in range(10)]
        selected,imu,info=replay99.aligned_input(self.out,(None,.022),scans)
        self.assertEqual((selected[0]['seq'],selected[-1]['seq']),(2,10))
        self.assertEqual(info['trimmed_start'],1)
        self.assertEqual(info['trimmed_end'],0)
        selected,imu,info=replay99.aligned_input(self.out,(None,-.002),scans)
        self.assertEqual((selected[0]['seq'],selected[-1]['seq']),(1,9))
        self.assertEqual(info['trimmed_end'],1)
        with self.assertRaises(ValueError):
            replay99.aligned_input(self.out,(None,1.5),scans)

    def test_camera_gap_counts_and_pairing(self):
        from as2_agent.mapping import sync99
        from capture99 import Recorder
        with Recorder(self.out,'camera') as rec:
            for rx in (100,160,2200):
                rec.write(rx*1000000,request_ns=(rx-25)*1000000)
        result=sync99.audit(self.out)
        self.assertIn('CAMERA_GAP',result['warnings'])
        self.assertEqual(result['camera']['gaps_over_240ms'],1)
        self.assertAlmostEqual(result['camera']['effective_hz'],.95,places=2)

    def test_static_data_not_reported_as_clock_reset(self):
        from as2_agent.mapping import replay99
        import numpy as np
        self.write_imu()
        tr=np.zeros((40,8))
        tr[:,0]=np.arange(40)*.1
        tr[:,-1]=1.
        self.assertEqual(replay99.compare_gyro(self.out,tr)['status'],'INSUFFICIENT_EXCITATION')

    def test_slow_camera_does_not_overlay_new_scan_on_old_image(self):
        from as2_agent.mapping import mapping99
        import cv2
        import numpy as np
        (self.out/'camera').mkdir()
        cv2.imwrite(str(self.out/'camera/000000001.jpg'),np.zeros((40,40,3),np.uint8))
        state={'camera':dict(count=1,last_rx_ns=20_000_000),
               'lidar':dict(count=2,last_rx_ns=2_000_000_000)}
        image=mapping99.preview(self.out,state,True)
        self.assertFalse(image.any())

    def test_stop_retains_bounded_imu_tail_only(self):
        import capture99
        from types import SimpleNamespace
        from unittest.mock import patch
        import os
        a=SimpleNamespace(out=self.out,role='imu',owner=os.getppid())
        (self.out/'STOP').touch()
        with patch.object(capture99.time,'monotonic',side_effect=[20.,20.05,20.1,21.]):
            n=sum(1 for _ in capture99.dds_cycles(a))
        self.assertGreater(n,0)
        a.role='lidar'
        self.assertEqual(list(capture99.dds_cycles(a)),[])

    def test_camera_recovers_and_records_reason(self):
        import capture99
        from as2_agent.mapping import sync99
        events=iter([(3104,None), TimeoutError(), (0,b'bad'), (0,b'\xff\xd8one\xff\xd9'),
                     (0,b'\xff\xd8one\xff\xd9'), (0,b'\xff\xd8two\xff\xd9')])
        class Client:
            def SetTimeout(self, timeout): self.timeout=timeout
            def GetImageSample(self):
                value=next(events)
                if isinstance(value,Exception):
                    raise value
                return value
        with capture99.Recorder(self.out,'camera') as rec:
            capture99.camera_loop(Client(),rec,lambda:rec.n==2)
        rows,_=sync99.rows(self.out,'camera')
        self.assertEqual(len(rows),2)
        self.assertEqual((self.out/'camera/000000002.jpg').read_bytes(),b'\xff\xd8two\xff\xd9')
        calls,partial=sync99.rows(self.out,'camera_requests')
        self.assertFalse(partial)
        self.assertEqual([x['status'] for x in calls],['TIMEOUT','TIMEOUT','BAD_JPEG','NEW','REPEATED','NEW'])
        self.assertEqual(calls[0]['code'],3104)
        self.assertLess(calls[0]['timeout_ms'],240)
        self.assertEqual(sync99.audit(self.out)['camera']['request_counts']['TIMEOUT'],2)

class Calibration(unittest.TestCase):
    def fixture(self,axes=(1,1,1)):
        import numpy as np
        from scipy.spatial.transform import Rotation, RotationSpline
        from scipy.interpolate import CubicSpline
        t=np.arange(0.,24.001,.1)
        angles=np.column_stack([.24*np.sin(2.1*t),.29*np.cos(1.62*t),
                                .46*np.sin(1.5*t+.22*np.sin(2.2*t))])*axes
        r=Rotation.from_euler('xyz',angles)
        x=np.column_stack([.21*np.sin(1.31*t),.31*np.cos(.72*t),.05*np.sin(1.76*t)])
        tr=np.column_stack([t,x,r.as_quat()])
        ts=np.arange(24001)*.001
        spline=RotationSpline(t,r)
        mount=Rotation.from_euler('xyz',[3,-4,6],degrees=True)
        arm=np.array([-.24,.025,-.06])
        g=mount.inv().apply(spline(ts,1))+[.013,-.008,.004]
        linear=CubicSpline(t,x+r.apply(arm))(ts,2)
        a=(spline(ts)*mount).inv().apply(linear+[0,0,9.81])+[.032,.06,-.03]
        return (tr,ts+1.432,g,a),mount,arm

    def test_known_time_frame_and_lever(self):
        from as2_agent.mapping import calibrate99
        from as2_agent.mapping import replay99
        import numpy as np
        from scipy.spatial.transform import Rotation
        data,mount,arm=self.fixture()
        result=calibrate99.estimate(*data,seed=-1.39)
        self.assertFalse(result['verified'])
        self.assertEqual(result['status'],'CANDIDATE_ONLY')
        self.assertAlmostEqual(result['tick_to_lidar_seconds'],-1.432,delta=.002)
        t=result['T_aligned_lidar_imu']
        self.assertLess((Rotation.from_quat(t[3:]).inv()*mount).magnitude(),.005)
        np.testing.assert_allclose(t[:3],arm,atol=.012)
        np.testing.assert_allclose(result['gyro_bias_rad_s'],[.013,-.008,.004],atol=.002)
        with self.assertRaises(ValueError):
            replay99.calibration(result)

    def test_no_yaw_still_observable(self):
        from as2_agent.mapping import calibrate99
        data,_,_=self.fixture((1,1,0))
        result=calibrate99.estimate(*data,seed=-1.40)
        self.assertAlmostEqual(result['tick_to_lidar_seconds'],-1.432,delta=.002)
        self.assertEqual(result['status'],'CANDIDATE_ONLY')

    def test_yaw_only_no_fake_lever(self):
        from as2_agent.mapping import calibrate99
        data,_,_=self.fixture((0,0,1))
        result=calibrate99.estimate(*data,seed=-1.4)
        self.assertAlmostEqual(result['tick_to_lidar_seconds'],-1.432,delta=.002)
        self.assertNotIn('T_aligned_lidar_imu',result)
        self.assertIn('LIMITED_ROTATION',result['issues'])

    def test_static_and_time_discontinuity(self):
        from as2_agent.mapping import calibrate99
        data,_,_=self.fixture((0,0,0))
        result=calibrate99.estimate(*data,seed=-1.4)
        self.assertEqual(result['status'],'INSUFFICIENT_EXCITATION')
        self.assertNotIn('tick_to_lidar_seconds',result)
        data[1][100:]+=.04
        with self.assertRaises(ValueError):
            calibrate99.estimate(*data,seed=-1.4)

    def test_changing_offset_not_promoted(self):
        from as2_agent.mapping import calibrate99
        data,_,_=self.fixture()
        data[1][:]+=data[0][-1,0]*.003*(data[1]-1.432)/24.
        result=calibrate99.estimate(*data,seed=-1.4)
        self.assertIn('OFFSET_UNSTABLE',result['issues'])
        self.assertNotIn('T_aligned_lidar_imu',result)

    def test_deskew_same_points_compared_to_still_frame(self):
        import numpy as np
        from unittest.mock import patch
        from as2_agent.mapping import calibrate99
        from scipy.spatial.transform import Rotation
        angles=np.r_[np.zeros(10),np.arange(0,1,.05)]
        tr=np.zeros((len(angles),8))
        tr[:,0]=np.arange(len(tr))*.1
        tr[:,4:]=Rotation.from_euler('z',angles).as_quat()
        rng=np.random.default_rng(43)
        fixed=rng.uniform([1,-1,-.3],[3,1,.4],size=(1500,3))
        dt=np.linspace(0,.099,len(fixed))
        def packet(folder,row):
            i=row['i']
            w=np.interp(i+dt*10,np.arange(len(tr)),angles)
            return np.column_stack([Rotation.from_euler('z',-w).apply(fixed),dt])
        scans=[dict(i=i,stamp_ns=round(t*1e9)) for i,t in enumerate(tr[:,0])]
        with patch('as2_agent.mapping.replay99.points',side_effect=packet):
            report=calibrate99.deskew(None,scans,tr)
        self.assertGreater(report['raw_mm'],15)
        self.assertLess(report['corrected_mm'],.01)
        self.assertEqual(report['improved'],report['scans'])

    def test_offline_and_capture_entry(self):
        import argparse
        from as2_agent.mapping import mapping99
        cli=argparse.ArgumentParser()
        mapping99.register(cli.add_subparsers(dest='op'))
        self.assertFalse(cli.parse_args(['capture']).calibrate)
        self.assertTrue(cli.parse_args(['capture','--calibrate']).calibrate)
        args=cli.parse_args(['calibrate','--folder','a','b'])
        self.assertEqual(args.folder,[Path('a'),Path('b')])
        self.assertEqual(args.op,'calibrate')
        self.assertFalse(args.refine)
        self.assertTrue(cli.parse_args(['calibrate','--refine']).refine)

    def test_read_only_prompts_and_no_false_approval(self):
        from as2_agent.mapping import mapping99
        from as2_agent.mapping import calibrate99
        cues=[mapping99.calibration_cue(s) for s in (1,6,15,23,31,40,48,57)]
        self.assertEqual(cues[0],cues[-1])
        self.assertEqual(cues[1:4],cues[4:7])
        self.assertEqual(len(set(cues)),4)
        text=calibrate99.summary([
            dict(source='a',status='REVIEW',angle_span_deg=[2,3,90],issues=['LIMITED_ROTATION'],
                 tick_to_lidar_seconds=-1.396,deskew=dict(scans=0),camera=dict(median_edge_px=None)),
            dict(source='b',status='INPUT_ERROR',error='无输入'),
        ])
        self.assertIn('俯仰',text)
        self.assertIn('无输入',text)
        self.assertIn('未启用',text)

class IndependentMount(unittest.TestCase):
    def test_verify_commands(self):
        import argparse
        from as2_agent.mapping import mapping99
        cli=argparse.ArgumentParser()
        mapping99.register(cli.add_subparsers(dest='op'))
        args=cli.parse_args(['capture','--seconds','60','--verify-imu','calibration_a'])
        self.assertEqual(args.verify_imu,Path('calibration_a'))
        args=cli.parse_args(['verify-imu','--reference','a','--trials','b','c'])
        self.assertEqual(args.trials,[Path('b'),Path('c')])

    def test_direct_comparison_and_review_status(self):
        from as2_agent.mapping import mount99
        import copy
        data,ref=self.fixture()
        ref.update(status='CANDIDATE_ONLY',issues=[])
        ref['lever']['split_difference_m']=.01
        prediction=mount99.predict(*data,-1.39,ref)
        self.assertEqual(mount99.compare(prediction,ref,ref)['status'],'CONSISTENT_ONLY')
        trial=copy.deepcopy(ref)
        trial['lever']['translation_m'][0]+=.12
        self.assertEqual(mount99.compare(prediction,ref,trial)['status'],'REVIEW')
        ref['status']='REVIEW'
        self.assertEqual(mount99.compare(prediction,ref,ref)['status'],'REVIEW')
        self.assertEqual(mount99.compare(prediction,ref,dict(issues=['LIMITED_ROTATION']))['status'],'PARTIAL')

    def fixture(self,axes=(1,1,1)):
        data,mount,arm=Calibration().fixture(axes)
        return data,dict(rotation_xyzw=mount.as_quat().tolist(),gyro_bias_rad_s=[.013,-.008,.004],
            lever=dict(translation_m=arm.tolist(),accel_bias_m_s2=[.032,.06,-.03]))

    def test_fixed_mount_no_refit_and_sign(self):
        from as2_agent.mapping import mount99
        from as2_agent.mapping import replay99
        data,reference=self.fixture()
        frozen=json.dumps(reference)
        fit=mount99.predict(*data,-1.39,reference)
        self.assertEqual(json.dumps(reference),frozen)
        self.assertAlmostEqual(fit['tick_to_lidar_seconds'],-1.432,delta=.002)
        self.assertLess(fit['fixed_rmse'],.01)
        self.assertGreater(fit['zero_arm_rmse'],.05)
        for pair in fit['offset_probe_rmse'].values():
            self.assertGreater(min(pair),fit['fixed_rmse'])
        self.assertFalse(fit['verified'])
        with self.assertRaises(ValueError):
            replay99.calibration(fit)
        reference['lever']['translation_m'][0]=.24
        wrong=mount99.predict(*data,-1.39,reference)
        self.assertGreater(wrong['fixed_rmse'],wrong['zero_arm_rmse'])
        self.assertIn('NO_PREDICTION_GAIN',wrong['issues'])

    def test_yaw_only_is_partial_even_when_prediction_improves(self):
        from as2_agent.mapping import mount99
        data,reference=self.fixture((0,0,1))
        fit=mount99.predict(*data,-1.39,reference)
        self.assertLess(fit['fixed_rmse'],fit['zero_arm_rmse'])
        self.assertIn('LIMITED_ROTATION',fit['issues'])
        for value in fit['offset_probe_rmse']['z']:
            self.assertAlmostEqual(value,fit['fixed_rmse'],places=7)
        self.assertFalse(fit['verified'])

    def test_same_or_copied_trial_is_not_independent(self):
        from as2_agent.mapping import mount99
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['capture_a','capture_b']:
                (root/name).mkdir()
                (root/name/'imu.jsonl').write_text('same data')
            used=set()
            mount99.register_capture(root,'capture_a',used)
            for name in ['capture_a','capture_b','../capture_a']:
                with self.assertRaises(ValueError):
                    mount99.register_capture(root,name,used)

class ReferenceCheck(unittest.TestCase):
    def test_moving_endpoint_and_held_out_returns(self):
        import numpy as np
        from unittest.mock import patch
        from as2_agent.mapping import refine99
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation
        rng=np.random.default_rng(2026)
        # Three fixed, mutually perpendicular patches. No return to the start.
        surfaces=rng.uniform(-1.,1.,(7500,3))
        for i in range(3):
            surfaces[i::3,i]=1.7
        t=np.arange(38)*.1
        dt=rng.uniform(0,.099,len(surfaces))
        step=np.clip((t-.9)/2.,0.,1.)
        poses=step[:,None]*np.array([.24,-.1,.03,.06,-.1,.22])
        spline=CubicSpline(t,poses)
        true=np.column_stack([t,poses[:,:3],Rotation.from_rotvec(poses[:,3:]).as_quat()])
        tr=true.copy()
        tr[10:,1:4]+=rng.normal(0,.008,(28,3))
        def points(folder,row):
            state=spline(row['i']*.1+dt)
            raw=Rotation.from_rotvec(state[:,3:]).inv().apply(surfaces-state[:,:3])
            return np.column_stack([raw,dt])
        scans=[dict(i=i,seq=i+1,stamp_ns=round(s*1e9)) for i,s in enumerate(t)]
        with patch('as2_agent.mapping.replay99.points',side_effect=points):
            corrected,info=refine99.refine(None,scans,tr)
        self.assertIsNotNone(corrected,info)
        self.assertLess(info['held_out_after_mm'],info['held_out_before_mm'])
        self.assertLess(np.linalg.norm(corrected[-1,1:4]-true[-1,1:4]),.01)
        self.assertGreater(np.linalg.norm(corrected[-1,1:4]),.20)
        np.testing.assert_array_equal(corrected[:,0],tr[:,0])
        self.assertFalse(info['verified'])

    def test_flat_floor_alone_cannot_constrain_lateral_position(self):
        import numpy as np
        from as2_agent.mapping import refine99
        from unittest.mock import patch
        pts=np.random.default_rng(9).uniform(-1.,1.,(6000,4))
        pts[:,2]=-.38
        pts[:,3]=abs(pts[:,3])*.1
        tr=np.zeros((50,8))
        tr[:,-1]=1.
        tr[:,0]=np.arange(len(tr))*.1
        scans=[dict(seq=i+1,stamp_ns=round(s*1e9)) for i,s in enumerate(tr[:,0])]
        with patch('as2_agent.mapping.replay99.points',return_value=pts):
            result,info=refine99.refine(None,scans,tr)
        self.assertIsNone(result)
        self.assertEqual(info['status'],'WEAK_GEOMETRY')

if __name__=='__main__':
    unittest.main()
