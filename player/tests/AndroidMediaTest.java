package dev.pilivr.zipplayer;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

// Android framework smoke test. Never attach a vault, print a link, save the
// rendered bits or poll for authorization. This class is not in the APK.
public final class AndroidMediaTest {
    private static void check(boolean ok){if(!ok)throw new AssertionError();}
    public static void main(String[] args){
        int failed=0;
        Bili api=new Bili();
        try {
            System.out.println("Android default sample="+new BitmapFactory.Options().inSampleSize);
            for(int page=1;page<=2;page++){
                int ok=0;
                Feed feed=api.feed(new Request(Route.HOME,page,"",""));
                for(Video v:feed.getVideos()){
                    if(v.getPoster().isEmpty())continue;
                    Bitmap bmp=CoverDecoder.INSTANCE.decode(Web.INSTANCE.image(v.getPoster()));
                    check(bmp!=null && bmp.getWidth()>0 && bmp.getHeight()>0);
                    bmp.recycle();
                    if(++ok==3)break;
                }
                check(ok==3);
                System.out.println("PASS Android BitmapFactory feed="+page+" covers="+ok);
            }
        } catch(Throwable e){System.out.println("FAIL poster "+e.getClass().getSimpleName());failed++;}
        try {
            QR request=api.loginCode();
            for(int n:new int[]{424,682}){
                Bitmap bitmap=LoginBitmap.INSTANCE.render(request.getLink(),n,n);
                int dark=0;
                for(int y=0;y<n;y+=4)for(int x=0;x<n;x+=4)if(bitmap.getPixel(x,y)==0xff000000)dark++;
                check(dark>n*n/120 && dark<n*n/24 && bitmap.getPixel(0,0)==-1);
                bitmap.recycle();
                System.out.println("PASS Android QR rendered in memory "+n);
            }
            api.cancelLogin();
        } catch(Throwable e){System.out.println("FAIL login "+e.getClass().getSimpleName());failed++;}
        System.exit(failed==0?0:1);
    }
}
