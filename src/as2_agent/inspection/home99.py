"""Loopback-only annotation of one parking pose. No sensor or motion client."""
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import threading
import webbrowser

import cv2

from as2_agent.mapping import atlas99
from as2_agent.inspection import patrol99 as patrol
from as2_agent.inspection.pose85 import HOME_RADIUS_M,HOME_FACE_RADIUS_M,HOME_HEADING_RAD
from as2_agent.inspection.report85 import _atomic,_json


def from_pixel(click,anchor,size,axes_deg):
    if (not isinstance(click,list) or len(click)!=3 or
            any(type(x) not in (float,int) or not math.isfinite(x) for x in click)):
        raise ValueError('请选择返回位置和机头方向。')
    x,y,heading=click
    if not (0<=x<size[0] and 0<=y<size[1] and abs(heading)<=360):
        raise ValueError('请在图内选择位置。')
    u,v=(x-anchor[0])/50,(anchor[1]-y)/50
    a=math.radians(axes_deg)
    c,s=math.cos(a),math.sin(a)
    return [float(c*u-s*v),float(s*u+c*v),math.remainder(a-math.radians(heading),math.tau)]


class Editor:
    def __init__(self,folder):
        self.folder=folder.resolve()
        snap,grid,lo,_,_=patrol.verified(self.folder)
        self.data=snap.data
        self.semantic=patrol.digest(self.folder/'semantic.json')
        marks=patrol.stage.read(self.folder/'marks.json')
        self.axes=marks['axes_deg']
        img,anchor,size=atlas99.floor_view(marks,grid,lo)
        self.anchor,self.size=anchor.tolist(),list(map(int,size))
        self.png=cv2.imencode('.png',img)[1].tobytes()
        self.token=secrets.token_urlsafe(24)
        self.lock=threading.Lock()
        self.file=self.folder/'home99.json'
        self.template=Path(__file__).with_suffix('.html').read_text(encoding='utf-8')

    def version(self):
        return patrol.digest(self.file) if self.file.exists() else None

    def page(self):
        with self.lock:
            home=patrol.read_home(self.folder,self.data)
            state=dict(token=self.token,size=self.size,anchor=self.anchor,axes=self.axes,
                zones=self.data['zones'],stations=self.data['stations'],version=self.version(),
                revision=self.data['revision'][:12],home=home,radius_m=HOME_RADIUS_M,
                settle_m=HOME_FACE_RADIUS_M,heading_deg=math.degrees(HOME_HEADING_RAD))
        return self.template.replace('__DATA__',json.dumps(state,ensure_ascii=False,
                allow_nan=False).replace('<',r'\u003c')).encode()

    def apply(self,body,save):
        with self.lock:
            if not isinstance(body,dict) or body.get('version')!=self.version():
                raise ValueError('固定点已被其他页面更新，请刷新后再试。')
            if patrol.digest(self.folder/'semantic.json')!=self.semantic:
                raise ValueError('底图已改变，请重启标注页面。')
            pose=from_pixel(body.get('click'),self.anchor,self.size,self.axes)
            home=dict(revision=self.data['revision'],parent_revision=self.data['parent_revision'],
                      semantic_sha256=self.semantic,pose=pose,source='MAP_CLICK',
                      saved_at=datetime.now().astimezone().isoformat(timespec='seconds'))
            route=patrol.check_home(self.folder,self.data,home)
            metres=sum(math.dist(a,b) for a,b in zip(route,route[1:]))
            if save:
                _atomic(self.file,_json(home))
                print('已保存固定返回点',self.file,flush=True)
            return dict(version=self.version(),pose=pose,route=route,metres=round(metres,2),saved=save)


class Handler(BaseHTTPRequestHandler):
    def reply(self,body,mime='application/json',status=200):
        if not isinstance(body,bytes):body=_json(body)
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get('Host')!=self.server.authority:
            return self.send_error(403)
        if self.path=='/floor.png':
            return self.reply(self.server.editor.png,'image/png')
        if self.path!='/':return self.send_error(404)
        try:
            self.reply(self.server.editor.page(),'text/html; charset=utf-8')
        except (ValueError,KeyError,OSError) as exc:
            self.reply(dict(error=str(exc)),status=409)

    def do_POST(self):
        editor=self.server.editor
        if (self.headers.get('Host')!=self.server.authority or
                self.headers.get('Origin')!='http://'+self.server.authority or
                self.headers.get('X-Map-Token')!=editor.token or
                self.headers.get_content_type()!='application/json' or self.path not in ('/check','/save')):
            return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=2048:raise ValueError('标注格式无效')
            payload=json.loads(self.rfile.read(n))
            self.reply(editor.apply(payload,self.path=='/save'))
        except (ValueError,OSError,KeyError,TypeError,OverflowError) as exc:
            self.reply(dict(error=str(exc)),status=400)

    def log_message(self,*args):pass


def server(folder,port):
    editor=Editor(folder)
    http=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    http.authority='127.0.0.1:'+str(http.server_port)
    http.editor=editor
    return http


def run(args):
    if not 0<=args.port<65536:raise ValueError('端口无效')
    with server(args.atlas,args.port) as http:
        url='http://'+http.authority+'/'
        print('笨笨 · 返回点标注',url,'仅本机访问。保存前请保留终端，Ctrl+C 关闭。',flush=True)
        if not args.no_browser:
            threading.Thread(target=webbrowser.open,args=(url,),daemon=True).start()
        try:http.serve_forever()
        except KeyboardInterrupt:pass
    return 0
