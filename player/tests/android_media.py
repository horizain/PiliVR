"""Run explicit guest diagnostics in an isolated, temporary Android VM without launching or stopping the player."""
from pathlib import Path
import re
import sys
import tempfile
import subprocess
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build import ROOT, JAVA, BUILD, JAR, APP_LIBS, BT, cp, javac
from install import adb

from verify import need

def guest(offline=False):
    test='FirstPartyTest' if offline else 'AndroidMediaTest'
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        tmp=Path(tmp)
        app=javac(tmp)
        out=tmp/'test'
        out.mkdir()
        subprocess.run([JAVA/'javac.exe','-encoding','UTF-8','--release','8','-classpath',
                        cp(JAR,tmp/'app.jar',*APP_LIBS),'-d',out,ROOT/'tests'/(test+'.java')],check=True)
        subprocess.run([JAVA/'java.exe','-cp',BT/'lib/d8.jar','com.android.tools.r8.D8','--min-api','29',
                        '--lib',JAR,'--classpath',tmp/'app.jar','--output',out,
                        out/'dev/pilivr/zipplayer'/(test+'.class')],check=True)
        jar=tmp/'guest.jar'
        with zipfile.ZipFile(jar,'w') as z:
            z.write(out/'classes.dex','classes.dex')
            z.write(app,'classes2.dex')
        need(adb("shell","getprop","ro.product.model")=="A9210","Expected PICO 4 Ultra")
        dest=adb("shell","mktemp -d /data/local/tmp/pilivr-guest-XXXXXXXX")
        need(re.fullmatch(r'/data/local/tmp/pilivr-guest-[A-Za-z0-9]+',dest),'unexpected temp directory')
        try:
            adb('push',jar,dest+'/guest.jar')
            adb('shell','chmod','0444',dest+'/guest.jar')
            # Only the test's own status lines leave the process. No scan content.
            output=adb('shell','CLASSPATH='+dest+'/guest.jar','app_process','/system/bin',
                       'dev.pilivr.zipplayer.'+test)
            result='\n'.join(l for l in output.splitlines() if l.startswith(('Android default','PASS Android')))
            print(result)
            need(result.count('PASS Android')==4,'incomplete guest media checks')
        finally:
            adb('shell','rm','-f',dest+'/guest.jar')
            adb('shell','rmdir',dest)

if __name__=='__main__':guest('--offline' in sys.argv)
