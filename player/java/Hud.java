package dev.pilivr.zipplayer;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PorterDuff;
import android.graphics.Typeface;
import android.os.SystemClock;
import android.text.TextPaint;
import android.text.TextUtils;
import java.util.Locale;
import java.util.Arrays;
import static dev.pilivr.zipplayer.MainActivity.*;

// Draw only on state changes (or every 400 ms while the time bar is showing).
final class Hud {
    static final String[] LEVEL={"2D","轻微","标准","增强"};
    static final int INK=0xfffafafa, DIM=0xcfffffff, MINT=0xffffffff;
    Bitmap image;
    Canvas c;
    final TextPaint p=new TextPaint(Paint.ANTI_ALIAS_FLAG|Paint.SUBPIXEL_TEXT_FLAG);
    private final int[] rects=new int[5*32];
    private int used=0;
    private int[] browseTargets;
    private void hit(int id,int x,int y,int w,int h){
        rects[used++]=id;rects[used++]=x;rects[used++]=y;
        rects[used++]=x+w;rects[used++]=y+h;
    }
    int[] targets(){return browseTargets!=null?browseTargets:Arrays.copyOf(rects,used);}
    static float seekRatio(int x){return Math.max(0,Math.min(1,(x-(float)Cinema.L)/(Cinema.R-Cinema.L)));}
    static String resolution(int w){return w+" × "+(w==320?192:w==384?224:288);}
    void box(float x,float y,float r,float b,float rad,int col){
        p.setColor(col);c.drawRoundRect(x,y,r,b,rad,rad,p);
    }
    void line(String s,float x,float y,float size,int color,boolean bold,float limit){
        p.setTypeface(bold?Typeface.DEFAULT_BOLD:Typeface.DEFAULT);p.setTextSize(size);
        p.setColor(color);p.setTextAlign(Paint.Align.LEFT);
        String text=TextUtils.ellipsize(s,p,limit,TextUtils.TruncateAt.END).toString();
        c.drawText(text,x,y,p);
    }
    void centered(String s,float x,float y,float size,int color,boolean bold,float limit){
        p.setTextSize(size);p.setTypeface(bold?Typeface.DEFAULT_BOLD:Typeface.DEFAULT);
        line(s,x-Math.min(limit,p.measureText(s))/2,y,size,color,bold,limit);
    }
    void button(int id,String label,int x,int y,int w,int h,boolean on){
        centered(label,x+w*.5f,y+h*.5f+11,32,on?MINT:INK,on,w-12);
        hit(id,x,y,w,h);
    }
    void rim(float x,float y,float radius,float width,int color){
        p.setStyle(Paint.Style.STROKE);p.setStrokeWidth(width);p.setColor(color);
        c.drawCircle(x,y,radius,p);p.setStyle(Paint.Style.FILL);
    }
    String time(long ms){
        long t=Math.max(0,ms/1000);
        return t>=3600?String.format(Locale.ROOT,"%d:%02d:%02d",t/3600,t/60%60,t%60):
            String.format(Locale.ROOT,"%02d:%02d",t/60,t%60);
    }
    void mark(float x,float y){
        p.setColor(MINT);
        Path path=new Path();
        path.moveTo(x,y);path.lineTo(x+36,y+22);path.lineTo(x,y+44);path.close();
        c.drawPath(path,p);
        box(x-12,y,x-6,y+44,3,0x9affffff);
    }
    Bitmap draw(MainActivity a){
        int width=a.display.eye;
        boolean browse=a.browsing();
        int height=browse?width*3/4:width*5/12;
        if(image==null||image.getWidth()!=width||image.getHeight()!=height){
            if(image!=null)image.recycle();
            image=Bitmap.createBitmap(width,height,Bitmap.Config.ARGB_8888);
            c=new Canvas(image);
            c.scale(width/1536f,width/1536f);
        }
        used=0;browseTargets=null;
        c.drawColor(Color.TRANSPARENT,PorterDuff.Mode.CLEAR);
        if(browse)browseTargets=a.browser.draw(c);
        else if(a.beforeScreen!=null)screen(a);
        else if(a.calibration)calibrate(a);
        else if(a.menu)list(a);
        else if(!a.ready){
            box(336,174,1200,466,38,0x800e0e0e);
            mark(432,252);
            line("PiliVR  3D",500,293,54,INK,true,600);
            line(a.failure.isEmpty()?"正在准备 ZipDepth 三档模型…":a.failure,418,386,36,DIM,false,744);
        }else bar(a);
        return image;
    }
    void list(MainActivity a){
        box(42,10,1494,630,40,0x9d101010);
        mark(98,51);
        line("本地片单",160,91,44,INK,true,330);
        int files=a.library.files.size(),samples=Library.SAMPLE_KEYS.length;
        int media=files+samples,nf=media+2,first=a.firstRow();
        line("播放设置",1033,88,37,INK,true,350);
        if(nf>5){
            if(first>0)button(PREV,"上一页",480,34,156,68,false);
            centered((first/5+1)+" / "+((nf+4)/5),706,80,30,DIM,true,118);
            if(first+5<nf)button(NEXT,"下一页",774,34,156,68,false);
        }
        box(974,48,977,532,1,0x32ffffff);
        for(int i=first;i<Math.min(first+5,nf);i++){
            int y=128+(i-first)*82;
            boolean on=i==a.selected;
            boolean current=(i<files&&a.library.files.get(i).equals(a.playingKey))||
                (i>=files&&i<media&&Library.SAMPLE_KEYS[i-files].equals(a.playingKey))||
                (i==media&&Library.DEMO.equals(a.playingKey));
            if(on)hit(-1,88,y,844,74);
            if(current)box(110,y+27,130,y+47,10,MINT);
            line(a.rows.get(i),150,y+50,35,INK,on,544);
            String label=i<files?(current?"当前影片":"影片"):
                i<media?"SBS 对照":i==media?"12 秒测试":"文件选择器";
            line(label,714,y+48,27,DIM,false,206);
            hit(ROW+i,88,y,844,74);
        }
        for(int j=0;j<6;j++){
            int i=nf+j;
            button(ROW+i,a.rows.get(i),1018,118+j*70,425,62,a.selected==i);
        }
        line("指向后扣扳机或按摇杆   ·   A / X 确认   ·   B / Y 返回",96,591,29,DIM,false,1106);
        button(MENU,"B / Y  返回",1216,549,224,62,false);
    }
    String rate(MainActivity a){
        return a.rateTenths>0?Math.round(a.rateTenths/10f)+" Hz":"读取中";
    }
    void scale(MainActivity a,int row,int y){
        boolean width=row==1,focus=a.screenIndex==row;
        int accent=focus?MINT:INK;
        int value=width?a.display.width:a.display.distance;
        line(width?"银幕宽度":"观看距离",98,y+12,35,accent,true,205);
        button(width?NARROW:NEAR,"−",306,y-35,110,70,false);
        int l=ScreenSettings.TRACK_L,r=ScreenSettings.TRACK_R;
        float x=l+(r-l)*a.display.position(row);
        box(l,y-5,r,y+5,5,0x53ffffff);
        if(x>l)box(l,y-5,x,y+5,5,MINT);
        p.setColor(MINT);c.drawCircle(x,y,14,p);
        if(focus)rim(x,y,22,2,MINT);
        hit(width?WIDTH_TRACK:DIST_TRACK,l-26,y-33,r-l+52,66);
        button(width?WIDE:FAR,"+",1180,y-35,110,70,false);
        line(String.format(Locale.ROOT,"%.1f m",value/10f),1320,y+13,36,accent,true,148);
    }
    void screen(MainActivity a){
        ScreenSettings d=a.display;
        box(42,12,1494,628,38,0x92101010);
        mark(99,48);
        line("银幕设置",159,87,43,INK,true,385);
        line("水平视角  "+d.angle()+"°",540,83,31,DIM,false,315);
        line(a.strength==0?"2D 原画":"ZipDepth   "+a.mode,866,83,31,DIM,false,324);
        centered("实际  "+rate(a),1330,83,31,a.rateTenths>=895?MINT:0xffffca80,true,254);
        box(94,115,1442,118,1,0x32ffffff);
        line("单眼渲染",98,182,35,a.screenIndex==0?MINT:INK,true,202);
        for(int i=0;i<3;i++){
            int w=ScreenSettings.EYES[i];
            button(w,w+" × "+w,306+385*i,134,366,76,d.eye==w);
        }
        String info=a.actualEye!=d.eye?"正在切换渲染分辨率…":
            "每眼影片层  "+d.eye+" × "+(d.eye*9/16)+"      界面层  "+d.eye+" × "+(d.eye*5/12)+
            (a.projection<d.eye?"      指针层  "+d.eye+" → "+a.projection:"");
        if(a.noteUntil>SystemClock.uptimeMillis())info=a.note;
        line(info,309,255,27,DIM,false,1132);
        scale(a,1,323);
        scale(a,2,423);
        box(94,492,1442,495,1,0x32ffffff);
        button(CANCEL,"B / Y  取消",94,525,185,74,false);
        centered("拖动圆点或点击加减   ·   摇杆上下选项，左右调整",627,572,27,DIM,false,676);
        button(DEFAULTS,"恢复默认",986,525,194,74,a.screenIndex==3);
        button(SAVE,"保存并返回",1194,525,250,74,a.screenIndex==4);
    }
    String mm(int tenths){
        return tenths==0?"读取中":String.format(Locale.ROOT,"%.1f mm",tenths/10f);
    }
    void calibrate(MainActivity a){
        box(40,10,1496,630,40,0xb4111111);
        mark(92,49);
        line("瞳距与辅助标定",152,87,42,INK,true,585);
        line("单眼看刻度是否清晰，双眼看中央十字能否对齐",705,83,30,DIM,false,755);
        box(92,116,1444,119,1,0x32ffffff);
        int sel=CAL_ACTIONS[a.calIndex];
        line("01   镜片瞳距",100,177,34,MINT,true,420);
        line(mm(a.systemTenths),100,254,57,INK,true,412);
        line("OpenXR 返回的眼位间距",100,308,28,DIM,false,420);
        line("镜片由 PICO 系统调节",100,356,28,DIM,false,420);
        button(IPD_SETTINGS,"打开系统瞳距",98,398,362,79,sel==IPD_SETTINGS);
        // Shared fixation target. The XR shader adds a different vertical half to each eye.
        rim(768,280,122,3,0x65ffffff);
        rim(768,280,92,3,INK);
        for(int k=0;k<48;k++){
            c.save();c.rotate(k*7.5f,768,280);
            boolean major=k%6==0;
            box(766,152,770,major?179:165,1,major?INK:DIM);
            c.restore();
        }
        box(695,278,762,282,2,INK);box(774,278,841,282,2,INK);
        rim(768,280,6,3,INK);
        centered("近",576,353,28,DIM,true,72);
        centered("远",960,353,28,DIM,true,72);
        centered("左眼上半线",666,457,28,0xff74f4dc,true,190);
        centered("右眼下半线",870,457,28,0xffffbb5d,true,190);
        line("02   影片虚拟眼距",1072,177,34,MINT,true,398);
        line(mm(a.draftTenths==0?a.systemTenths:a.draftTenths),1072,254,54,INK,true,382);
        line(a.draftTenths==0?"跟随系统  ·  仅调影片视差":"手动  ·  仅调影片视差",1072,301,27,DIM,false,384);
        button(LESS,"− 0.5",1070,324,177,67,sel==LESS);
        button(MORE,"+ 0.5",1262,324,177,67,sel==MORE);
        button(AUTO,"恢复跟随系统",1070,405,369,72,sel==AUTO);
        box(92,510,1444,513,1,0x32ffffff);
        button(CANCEL,"B / Y  取消",98,535,220,70,sel==CANCEL);
        String hint=a.noteUntil>SystemClock.uptimeMillis()?a.note:"摇杆左右微调，上下选择   ·   扳机确认";
        centered(hint,726,582,29,DIM,false,782);
        button(SAVE,"保存并返回",1154,535,285,70,sel==SAVE);
    }
    void bar(MainActivity a) {
        Playback v=a.video;
        String title=v.item!=null?v.item.getLabel():a.library.title(a.playingKey==null?a.library.last():a.playingKey);
        long t=a.seekPreview>=0?a.seekPreview:v.time();
        String status=!a.failure.isEmpty()?a.failure:a.ended?"播放结束":
            v.network!=null&&v.buffering<100&&!a.paused?"正在缓冲  "+v.buffering+"%":
            !v.started?"正在打开影片…":a.muted?"测试静音":"";
        if(a.failure.isEmpty()&&a.noteUntil>SystemClock.uptimeMillis())status=a.note;
        if(a.seekPreview>=0)status="松开跳转    "+time(t);
        browseTargets=a.browser.transport(c,new NowPlaying(title,t,v.duration(),a.paused,a.ended,
            a.seekPreview>=0,status,a.mode,a.strength,a.inspection,a.actualEye>0?a.actualEye:a.display.eye,
            Math.round(a.rateTenths/10f),v.width,v.height,a.quickSettings,a.playFocus,
            a.display.width,a.display.distance,a.spaceDepth));
    }
}

