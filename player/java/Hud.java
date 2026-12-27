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
    private UiPalette night;
    private int ink,dim,highlight;
    static final int IPD_TRACK_L=1074, IPD_TRACK_R=1430;
    Bitmap image,playlistImage,sideSettingsImage;
    Canvas c,playlistCanvas,sideSettingsCanvas;
    final TextPaint p=new TextPaint(Paint.ANTI_ALIAS_FLAG|Paint.SUBPIXEL_TEXT_FLAG);
    private final int[] rects=new int[5*32];
    private int used=0;
    private int[] browseTargets,playlistTargetsCache,sideSettingsTargetsCache;
    private void hit(int id,int x,int y,int w,int h){
        rects[used++]=id;rects[used++]=x;rects[used++]=y;
        rects[used++]=x+w;rects[used++]=y+h;
    }
    int[] targets(){return browseTargets!=null?browseTargets:Arrays.copyOf(rects,used);}
    int[] playlistTargets(){return playlistTargetsCache!=null?playlistTargetsCache:new int[0];}
    int[] sideSettingsTargets(){return sideSettingsTargetsCache!=null?sideSettingsTargetsCache:new int[0];}
    static float seekRatio(int x){return Cinema.seekRatio(x,false);}
    static float seekRatio(int x,boolean dock){return Cinema.seekRatio(x,dock);}
    static String resolution(int w){return "DA2 "+w+" × "+Cinema.depthHeight(w);}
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
        if(on&&night!=null)box(x,y,x+w,y+h,h*.5f,night.getSelected());
        centered(label,x+w*.5f,y+h*.5f+11,32,on?highlight:ink,on,w-12);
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
        p.setColor(highlight);
        Path path=new Path();
        path.moveTo(x,y);path.lineTo(x+36,y+22);path.lineTo(x,y+44);path.close();
        c.drawPath(path,p);
        box(x-12,y,x-6,y+44,3,0x9affffff);
    }
    Bitmap draw(MainActivity a){
        night=a.browser!=null&&a.browser.nightMode()?UiPaletteKt.getNightPalette():null;
        ink=night!=null?night.getInk():0xfffafafa;
        dim=night!=null?night.getSub():0xcfffffff;
        highlight=night!=null?night.getAccent():0xffffffff;
        boolean browse=a.browsing();
        int width=browse?1536:a.display.eye;
        int height=browse?1344:width*5/12;
        if(image==null||image.getWidth()!=width||image.getHeight()!=height){
            if(image!=null)image.recycle();
            image=Bitmap.createBitmap(width,height,Bitmap.Config.ARGB_8888);
            c=new Canvas(image);
            if(width!=1536)c.scale(width/1536f,width/1536f);
        }
        used=0;browseTargets=null;
        c.drawColor(Color.TRANSPARENT,PorterDuff.Mode.CLEAR);
        if(browse)browseTargets=a.browser.draw(c);
        else if(a.beforeScreen!=null)screen(a);
        else if(a.calibration)calibrate(a);
        else if(a.menu)list(a);
        else if(!a.ready){
            box(336,174,1200,466,38,night!=null?night.getPanel():0x800e0e0e);
            mark(432,252);
            line("PiliVR  3D",500,293,54,ink,true,600);
            line(a.failure.isEmpty()?"正在准备 DA2 立体模型…":a.failure,418,386,36,dim,false,744);
        }else bar(a);
        return image;
    }
    Bitmap drawPlaylist(MainActivity a){
        int pw=Math.max(64,(a.display.eye*420/1536)&~3);
        int ph=Math.max(64,(a.display.eye*820/1536)&~3);
        if(playlistImage==null||playlistImage.getWidth()!=pw||playlistImage.getHeight()!=ph){
            if(playlistImage!=null)playlistImage.recycle();
            playlistImage=Bitmap.createBitmap(pw,ph,Bitmap.Config.ARGB_8888);
            playlistCanvas=new Canvas(playlistImage);
            playlistCanvas.scale(pw/420f,ph/820f);
        }
        playlistCanvas.drawColor(Color.TRANSPARENT,PorterDuff.Mode.CLEAR);
        playlistTargetsCache=a.browser.playlist(playlistCanvas);
        return playlistImage;
    }
    Bitmap drawSideSettings(MainActivity a){
        int pw=Math.max(64,(a.display.eye*420/1536)&~3);
        int ph=Math.max(64,(a.display.eye*820/1536)&~3);
        if(sideSettingsImage==null||sideSettingsImage.getWidth()!=pw||sideSettingsImage.getHeight()!=ph){
            if(sideSettingsImage!=null)sideSettingsImage.recycle();
            sideSettingsImage=Bitmap.createBitmap(pw,ph,Bitmap.Config.ARGB_8888);
            sideSettingsCanvas=new Canvas(sideSettingsImage);
            sideSettingsCanvas.scale(pw/420f,ph/820f);
        }
        sideSettingsCanvas.drawColor(Color.TRANSPARENT,PorterDuff.Mode.CLEAR);
        sideSettingsTargetsCache=a.browser.sideSettings(sideSettingsCanvas,buildNowPlaying(a));
        return sideSettingsImage;
    }
    void list(MainActivity a){
        box(42,10,1494,630,40,night!=null?night.getPanel():0x9d101010);
        mark(98,51);
        line("本地片单",160,91,44,ink,true,330);
        java.util.List<String> fileList=a.library.snapshotFiles();
        int files=fileList.size();
        int media=files,nf=media+2;
        java.util.ArrayList<String> titles=new java.util.ArrayList<>();
        for(String key:fileList)titles.add(a.library.title(key));
        titles.add("1080P 测试片");titles.add("打开其他视频");titles.add("瞳距与标定");titles.add("银幕设置");
        titles.add("切换音轨");titles.add(a.strength==0?"恢复 3D":"对比 2D 原画");titles.add("从头播放");titles.add("退出播放器");
        int first=Math.max(0,Math.min(a.firstRow(),Math.max(0,(nf-1)/5*5)));
        line("播放设置",1033,88,37,ink,true,350);
        if(nf>5){
            if(first>0)button(PREV,"上一页",480,34,156,68,false);
            centered((first/5+1)+" / "+((nf+4)/5),706,80,30,dim,true,118);
            if(first+5<nf)button(NEXT,"下一页",774,34,156,68,false);
        }
        box(974,48,977,532,1,0x32ffffff);
        for(int i=first;i<Math.min(first+5,nf);i++){
            int y=128+(i-first)*82;
            boolean on=i==a.selected;
            boolean current=(i<files&&fileList.get(i).equals(a.playingKey))||
                (i==media&&Library.DEMO.equals(a.playingKey));
            if(on){
                if(night!=null)box(88,y,932,y+74,20,night.getSelected());
                else hit(-1,88,y,844,74);
            }
            if(current)box(110,y+27,130,y+47,10,highlight);
            line(titles.get(i),150,y+50,35,ink,on,544);
            String label=i<files?(current?"当前影片":"影片"):
                i==media?"12 秒测试":"文件选择器";
            line(label,714,y+48,27,dim,false,206);
            hit(ROW+i,88,y,844,74);
        }
        for(int j=0;j<6;j++){
            int i=nf+j;
            button(ROW+i,titles.get(i),1018,118+j*70,425,62,a.selected==i);
        }
        line("指向后扣扳机或按摇杆   ·   A / X 确认   ·   B / Y 返回",96,591,29,dim,false,1106);
        button(MENU,"B / Y  返回",1216,549,224,62,false);
    }
    String rate(MainActivity a){
        return a.rateTenths>0?Math.round(a.rateTenths/10f)+" Hz":"读取中";
    }
    void scale(MainActivity a,int row,int y){
        boolean width=row==1,focus=a.screenIndex==row;
        int accent=focus?highlight:ink;
        int value=width?a.display.width:a.display.distance;
        line(width?"银幕宽度":"观看距离",98,y+12,35,accent,true,205);
        button(width?NARROW:NEAR,"−",306,y-35,110,70,false);
        int l=ScreenSettings.TRACK_L,r=ScreenSettings.TRACK_R;
        float x=l+(r-l)*a.display.position(row);
        box(l,y-5,r,y+5,5,0x53ffffff);
        if(x>l)box(l,y-5,x,y+5,5,highlight);
        p.setColor(highlight);c.drawCircle(x,y,14,p);
        if(focus)rim(x,y,22,2,highlight);
        hit(width?WIDTH_TRACK:DIST_TRACK,l-26,y-33,r-l+52,66);
        button(width?WIDE:FAR,"+",1180,y-35,110,70,false);
        line(String.format(Locale.ROOT,"%.1f m",value/10f),1320,y+13,36,accent,true,148);
    }
    void screen(MainActivity a){
        ScreenSettings d=a.display;
        box(42,12,1494,628,38,night!=null?night.getPanel():0x92101010);
        mark(99,48);
        line("银幕设置",159,87,43,ink,true,385);
        line("水平视角  "+d.angle()+"°",540,83,31,dim,false,315);
        line(a.strength==0?"2D 原画":"DA2   "+a.mode,866,83,31,dim,false,324);
        centered("实际  "+rate(a),1330,83,31,a.rateTenths>0?highlight:dim,true,254);
        box(94,115,1442,118,1,0x32ffffff);
        line("单眼渲染",98,182,35,a.screenIndex==0?highlight:ink,true,202);
        for(int i=0;i<3;i++){
            int w=ScreenSettings.EYES[i];
            button(w,w+" × "+w,306+385*i,134,366,76,d.eye==w);
        }
        String info=a.actualEye!=d.eye?"正在切换渲染分辨率…":
            "每眼影片层  "+d.eye+" × "+(d.eye*9/16)+"      界面层  "+d.eye+" × "+(d.eye*5/12)+
            (a.projection<d.eye?"      指针层  "+d.eye+" → "+a.projection:"");
        if(a.noteUntil>SystemClock.uptimeMillis())info=a.note;
        line(info,309,244,26,dim,false,1132);
        scale(a,1,293);
        scale(a,2,377);
        line("播放刷新率",98,474,34,a.screenIndex==3?highlight:ink,true,202);
        for(int i=0;i<ScreenSettings.RATES.length;i++){
            int hz=ScreenSettings.RATES[i];
            button(DISPLAY_HZ+i,hz==0?"自动":hz+" Hz",306+385*i,426,366,68,d.playbackHz==hz);
        }
        box(94,508,1442,511,1,0x32ffffff);
        button(CANCEL,"B / Y  取消",94,525,185,74,false);
        centered("播放时生效，设备不支持时自动匹配",627,572,27,dim,false,676);
        button(DEFAULTS,"恢复默认",986,525,194,74,a.screenIndex==4);
        button(SAVE,"保存并返回",1194,525,250,74,a.screenIndex==5);
    }
    String mm(int tenths){
        return tenths==0?"读取中":String.format(Locale.ROOT,"%.1f mm",tenths/10f);
    }
    private void calCard(float x,float y,float w,float h,int fill,int border){
        if(border!=0){
            box(x,y,x+w,y+h,16,border);
            box(x+2,y+2,x+w-2,y+h-2,14,fill);
        }else box(x,y,x+w,y+h,15,fill);
    }
    private void calButton(int id,String label,int x,int y,int w,int h,boolean on,boolean primary,float size){
        int border=on&&!primary?0xff74f4dc:0;
        int fill=primary?0xff74f4dc:(on?0xff1c3d38:0xff222d38);
        int text=primary?0xff0b1c1a:(on?0xffa2f9e8:ink);
        if(night!=null){
            border=on&&!primary?night.getSelectedStroke():0;
            fill=primary?night.getAction():(on?night.getSelected():night.getControl());
            text=primary?night.getOnAction():(on?highlight:ink);
        }
        calCard(x,y,w,h,fill,border);
        centered(label,x+w*.5f,y+h*.5f+size*.35f,size,text,on||primary,w-14);
        hit(id,x,y,w,h);
    }
    void calibrate(MainActivity a){
        final int mint=0xff74f4dc,amber=0xffffbb5d;
        box(40,10,1496,630,40,night!=null?night.getPanel():0xd90d141c);
        box(76,32,84,74,4,mint);
        line("瞳距与立体舒适度标定",98,64,38,ink,true,680);
        line("双眼注视中央十字：青/橙竖线对齐且左右深浅环清晰无重影即最佳",98,98,23,dim,false,1000);
        float deg=a.comfortDisparityDeg(a.draftTenths,a.draftConvSteps);
        boolean comfy=deg<=0.85f;
        box(1150,30,1460,90,28,comfy?0x2e74f4dc:0x3dffbb5d);
        centered(String.format(Locale.ROOT,"%s %.2f° %s",comfy?"✓":"!",deg,comfy?"舒适融合区":"立体偏强"),
            1305,67,25,comfy?mint:amber,true,294);
        box(76,112,1460,114,1,0x24ffffff);
        box(486,130,488,498,1,0x20ffffff);
        box(1044,130,1046,498,1,0x20ffffff);

        int sel=CAL_ACTIONS[a.calIndex];
        int sys=a.systemTenths>0?a.systemTenths:640;
        int softVt=Math.max(580,Math.min(720,Math.round(sys*0.85f/5f)*5));
        int cineVt=Math.max(580,Math.min(720,Math.round(sys*1.10f/5f)*5));
        int activePreset=(a.draftTenths==softVt&&a.draftConvSteps==-2)?0:
            (a.draftTenths==0&&a.draftConvSteps==0)?1:
            (a.draftTenths==cineVt&&a.draftConvSteps==1)?2:-1;

        // 01 Physical lenses and one-tap presets.
        line("01  物理镜片与预设",76,148,25,mint,true,376);
        line(mm(a.systemTenths),76,204,50,ink,true,376);
        line("PICO 物理镜片间距",76,234,21,dim,false,376);
        calButton(CAL_PRESET_SOFT,"护眼柔和",76,244,376,48,activePreset==0||sel==CAL_PRESET_SOFT,false,23);
        calButton(CAL_PRESET_AUTO,"跟随系统",76,298,376,48,activePreset==1||sel==CAL_PRESET_AUTO,false,23);
        calButton(CAL_PRESET_CINEMA,"影院立体",76,352,376,48,activePreset==2||sel==CAL_PRESET_CINEMA,false,23);
        calButton(IPD_SETTINGS,"调节 PICO 电动瞳距",76,408,376,68,sel==IPD_SETTINGS,false,26);

        // Shared fixation target. Native shader draws the Nonius half-lines and stereo rings.
        int cx=768,cy=274;
        p.setColor(0x59050a10);c.drawCircle(cx,cy,142,p);
        for(int k=0;k<48;k++){
            c.save();c.rotate(k*7.5f,cx,cy);
            p.setColor(k%6==0?0xd9ffffff:0x73ffffff);p.setStrokeWidth(k%6==0?3f:2f);
            c.drawLine(cx,cy-134,cx,cy-(k%6==0?114:121),p);
            c.restore();
        }
        p.setStrokeWidth(2f);rim(cx,cy,90,2.5f,0xe6ffffff);
        box(cx-68,cy-1,cx+68,cy+1,1,0x99ffffff);
        p.setColor(0xfffafafa);c.drawCircle(cx,cy,4.5f,p);
        int[] planeX={590,768,946};
        String[] planeNames={"近 · 出屏","屏面基准","远 · 景深"};
        int[] planeColors={mint,0xfffafafa,amber};
        for(int i=0;i<3;i++){
            box(planeX[i]-18,410,planeX[i]+18,413,2,planeColors[i]);
            centered(planeNames[i],planeX[i],433,22,planeColors[i],true,170);
        }
        centered("左眼青线  |  右眼橙线  (闭单眼查清晰度)",cx,458,20,dim,false,430);

        // 02 Virtual eye spacing, continuous IPD track and convergence plane.
        line("02  虚拟眼距与会聚",1068,148,25,mint,true,390);
        int effTenths=a.draftTenths==0?sys:a.draftTenths;
        String vtLabel=a.draftTenths==0?
            String.format(Locale.ROOT,"跟随系统 (%.1f mm)",effTenths/10f):
            String.format(Locale.ROOT,"手动 %.1f mm",effTenths/10f);
        line(vtLabel,1068,200,35,ink,true,390);
        float ratio=Math.max(0f,Math.min(1f,(effTenths-580)/140f));
        float knobX=IPD_TRACK_L+(IPD_TRACK_R-IPD_TRACK_L)*ratio;
        box(IPD_TRACK_L,234,IPD_TRACK_R,242,4,0x38ffffff);
        if(knobX>IPD_TRACK_L+1)box(IPD_TRACK_L,234,knobX,242,4,mint);
        for(int t=580;t<=720;t+=10){
            float tx=IPD_TRACK_L+(t-580)*(IPD_TRACK_R-IPD_TRACK_L)/140f;
            box(tx-1,246,tx+1,252,1,0x44ffffff);
        }
        p.setColor(mint);c.drawCircle(knobX,238,15,p);
        rim(knobX,238,21,2,0x88ffffff);
        hit(IPD_TRACK,IPD_TRACK_L,210,IPD_TRACK_R-IPD_TRACK_L,56);
        calButton(LESS,"−0.5",1068,276,188,54,sel==LESS,false,26);
        calButton(MORE,"+0.5",1270,276,188,54,sel==MORE,false,26);

        String convStatus=a.draftConvSteps<0?"推远 "+a.draftConvSteps:a.draftConvSteps>0?"出屏 +"+a.draftConvSteps:"标准 0";
        int convColor=a.draftConvSteps==0?ink:(a.draftConvSteps<0?mint:amber);
        line("会聚平面（防斗鸡眼）",1068,380,22,dim,true,250);
        line(convStatus,1332,380,24,convColor,true,126);
        calButton(CONV_LESS,"← 推远护眼",1068,408,188,68,a.draftConvSteps<0||sel==CONV_LESS,false,23);
        calButton(CONV_MORE,"增强出屏 →",1270,408,188,68,a.draftConvSteps>0||sel==CONV_MORE,false,23);

        box(76,512,1460,514,1,0x24ffffff);
        calButton(CANCEL,"B / Y 取消",76,528,220,68,sel==CANCEL,false,24);
        boolean noted=a.noteUntil>SystemClock.uptimeMillis();
        String hint=noted?a.note:"拖动滑杆或一键预设实时预览  ·  取消不保存";
        centered(hint,612,573,22,noted?mint:dim,false,596);
        calButton(AUTO,"恢复跟随系统",928,528,224,68,a.draftTenths==0&&a.draftConvSteps==0,false,23);
        calButton(SAVE,"保存并生效",1172,528,286,68,sel==SAVE,true,27);
    }
    NowPlaying buildNowPlaying(MainActivity a) {
        Playback v=a.video;
        String title=v!=null&&v.item!=null?v.item.getLabel():a.library.title(a.playingKey==null?a.library.last():a.playingKey);
        long t=a.seekPreview>=0?a.seekPreview:v!=null?v.time():0;
        String status=!a.failure.isEmpty()?a.failure:a.ended?"播放结束":
            v!=null&&v.network!=null&&v.buffering<100&&!a.paused?"正在缓冲  "+v.buffering+"%":
            v==null||!v.started?"正在打开影片…":a.muted?"测试静音":"";
        if(a.failure.isEmpty()&&a.noteUntil>SystemClock.uptimeMillis())status=a.note;
        if(a.seekPreview>=0){
            if(a.stickSeekActive){
                status=PlaybackTiming.stickSeekLabel(a.stickSeekDeltaMs)+"    ·    "+time(t);
            }else status=(a.paused?"松开选定位置    ":"松开跳转    ")+time(t);
        }
        if(status.isEmpty()&&a.paused&&v!=null&&v.hasPausedSeek())
            status="继续播放时跳至 "+time(t);
        if(status.isEmpty()&&!a.paused&&v!=null&&!v.cadence.isEmpty())
            status=v.cadence+(a.rateTenths>0?" · 屏幕 "+rate(a):"");
        boolean expanded=a.quickSettings||(a.theaterActive()&&a.browser.snapshot().getSettingsVisible());
        return new NowPlaying(title,t,v!=null?v.duration():0,a.paused,a.ended,
            a.seekPreview>=0,status,a.mode,a.strength,a.inspection,a.actualEye>0?a.actualEye:a.display.eye,
            Math.round(a.rateTenths/10f),v!=null?v.width:1920,v!=null?v.height:1080,expanded,a.playFocus,
            a.display.width,a.display.distance,a.spaceDepth,a.interpolationEnabled,a.captionMode,
            a.browser.edgeModeCode(),a.browser.fadeStrength(),a.browser.snapshot().getPlaylistVisible(),
            a.browser.stereoFormatCode(),a.browser.audioOffsetMs(),
            a.browser!=null?a.browser.playbackRate():1.0f,
            a.browser!=null&&a.browser.danmakuEnabled(),
            a.browser!=null?a.browser.danmakuArea():0.50f,
            a.video!=null&&a.video.isLive,
            a.browser!=null&&a.browser.passthroughMode(),
            a.ldiMode, a.contentPreset, a.hudMaskEnabled,
            v!=null&&v.localDecoderAvailable(),v!=null&&v.softwareDecoder(),a.ecoMotion,a.display.playbackHz,
            a.browser.nightMode());
    }
    void bar(MainActivity a) {
        NowPlaying view=buildNowPlaying(a);
        if(a.theaterActive()&&!a.quickSettings)browseTargets=a.browser.dock(c,view);
        else browseTargets=a.browser.transport(c,view);
    }
}

