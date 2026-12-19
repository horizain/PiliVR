"""Smoke-test a public DASH pair on Windows using LibVLC 3. No playback window or device audio."""
import ctypes as c
import os
import sys
import time
from prepare_vlc import root

agent,ref,video,audio=(sys.stdin.buffer.readline().strip() for _ in range(4))
directory=os.add_dll_directory(str(root))
os.environ["VLC_PLUGIN_PATH"]=str(root/"plugins")
lib=c.CDLL(str(root/"libvlc.dll"))
ptr=c.c_void_p
i=c.c_int
s=c.c_char_p
t=c.c_longlong

def bind(symbol,returns,*args):
    fn=getattr(lib,"libvlc_"+symbol)
    fn.argtypes=args
    fn.restype=returns
    return fn

class Stats(c.Structure):
    _fields_=[("read",i),("bitrate",c.c_float),("demux",i),("rate",c.c_float),("corrupt",i),("discontinuity",i),
              ("decoded_video",i),("decoded_audio",i),("displayed",i),("lost",i),("played",i),("lost_audio",i),
              ("sent",i),("sent_bytes",i),("send_rate",c.c_float)]

options=[b"--ignore-config",b"--quiet",b"--intf=dummy",b"--no-video-title-show",b"--vout=dummy",b"--aout=dummy",
         b"--no-sub-autodetect-file",b"--network-caching=1500",b"--http-user-agent="+agent,b"--http-referrer="+ref]
engine=bind("new",ptr,i,c.POINTER(s))(len(options),(s*len(options))(*options))
if not engine:raise RuntimeError("LibVLC init")
media=bind("media_new_location",ptr,ptr,s)(engine,video)
if not media:raise RuntimeError("media")
for opt in (b":network-caching=1500",b":http-referrer="+ref,b":http-user-agent="+agent,b":no-spu",b":start-time=8.0"):
    bind("media_add_option",None,ptr,s)(media,opt)
assert bind("media_slaves_add",i,ptr,i,c.c_uint,s)(media,1,4,audio)==0
player=bind("media_player_new_from_media",ptr,ptr)(media)
if not player:raise RuntimeError("player")
get_time=bind("media_player_get_time",t,ptr)
get_state=bind("media_player_get_state",i,ptr)
get_stats=bind("media_get_stats",i,ptr,c.POINTER(Stats))
get_audio=bind("audio_get_track",i,ptr)
get_video=bind("video_get_track",i,ptr)
set_time=bind("media_player_set_time",None,ptr,t)
pause=bind("media_player_set_pause",None,ptr,i)
stats=Stats()
def report(tag):
    print(tag,"state",get_state(player),"time_ms",get_time(player),
          "tracks",get_video(player),get_audio(player),"decoded",stats.decoded_video,stats.decoded_audio,
          "output",stats.displayed,stats.played,"lost",stats.lost,flush=True)
try:
    assert bind("media_player_play",i,ptr)(player)==0
    beginning=time.monotonic()
    jumped=False
    while time.monotonic()-beginning<32:
        time.sleep(.2)
        get_stats(media,c.byref(stats))
        if get_state(player) in (6,7):break
        if get_time(player)>9750 and stats.decoded_audio>0 and stats.decoded_video>0 and not jumped:
            report("PLAY")
            pause(player,1)
            time.sleep(.4)
            assert get_state(player)==4
            report("PAUSE")
            pause(player,0)
            time.sleep(.4)
            frames=stats.decoded_video
            buffers=stats.decoded_audio
            set_time(player,26000)
            jumped=True
        if jumped and get_time(player)>27300 and stats.decoded_video>frames+8 and stats.decoded_audio>buffers+8:
            report("SEEK")
            print("PASS desktop DASH decode, nonzero start, pause, resume, seek",flush=True)
            break
    else:report("TIMEOUT")
    assert jumped and get_time(player)>27300 and stats.decoded_video>frames+8 and stats.decoded_audio>buffers+8
finally:
    report("END")
    bind("media_player_stop",None,ptr)(player)
    bind("media_player_release",None,ptr)(player)
    bind("media_release",None,ptr)(media)
    bind("release",None,ptr)(engine)
