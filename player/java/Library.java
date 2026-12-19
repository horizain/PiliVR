package dev.pilivr.zipplayer;

import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;
import android.util.Log;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

final class Library {
    static final String DEMO="demo";
    static final int CAP=10;
    final Context app;
    final SharedPreferences prefs;
    final ArrayList<String> files=new ArrayList<>();
    Library(Context app) {
        this.app=app;
        prefs=app.getSharedPreferences("cinema",Context.MODE_PRIVATE);
        for(int i=0;i<CAP;i++) {
            String key=prefs.getString("file."+i,null);
            if(key!=null&&!files.contains(key))files.add(key);
        }
    }
    String last() {
        String last=prefs.getString("last",null);
        if(DEMO.equals(last)||files.contains(last))return last;
        return files.isEmpty()?DEMO:files.get(0);
    }
    String title(String key) {
        if(DEMO.equals(key))return "1080P 测试片";
        String name=prefs.getString("name."+key,"本地影片");
        String lower=name.toLowerCase(Locale.ROOT);
        if(lower.startsWith("let.the.bullets.fly."))return "让子弹飞";
        if(name.startsWith("捕风追影."))return "捕风追影";
        return name.replaceFirst("\\.[a-zA-Z0-9]{2,5}$","");
    }
    String add(Intent intent) {
        Uri uri=intent.getData();
        if(uri==null||!"content".equals(uri.getScheme()))return null;
        String key=uri.toString();
        try {
            String type=app.getContentResolver().getType(uri);
            if(type!=null && !type.startsWith("video/") && !type.equals("application/octet-stream")
                    && !type.equals("application/x-matroska"))throw new IOException("not a movie");
            String name="本地影片";
            try(Cursor c=app.getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
                if(c!=null&&c.moveToFirst()&&!c.isNull(0))name=c.getString(0);
            }
            try(AssetFileDescriptor fd=open(key)){
                if(fd==null)throw new IOException("no file");
            }
            boolean kept=false;
            if((intent.getFlags()&Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)!=0){
                try{
                    app.getContentResolver().takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    kept=true;
                }catch(SecurityException denied){Log.w(MainActivity.TAG,"Provider only gave temporary access");}
            }
            if(!files.contains(key)){
                if(files.size()==CAP){
                    String old=files.remove(CAP-1);
                    try{app.getContentResolver().releasePersistableUriPermission(Uri.parse(old),Intent.FLAG_GRANT_READ_URI_PERMISSION);}
                    catch(SecurityException ignored){}
                    prefs.edit().remove("name."+old).remove("time."+old).apply();
                }
                files.add(key);
            }
            SharedPreferences.Editor edit=prefs.edit().putString("name."+key,name);
            for(int i=0;i<files.size();i++)edit.putString("file."+i,files.get(i));
            edit.apply();
            Log.i(MainActivity.TAG,"ADDED slot="+files.indexOf(key)+" persistent="+kept+" type="+type);
            return key;
        }catch(Exception problem){
            Log.e(MainActivity.TAG,"Cannot read selected video "+problem.getClass().getSimpleName());
            return null;
        }
    }
    AssetFileDescriptor open(String key) throws IOException {
        if(DEMO.equals(key))return app.getAssets().openFd("demo.mp4");
        return app.getContentResolver().openAssetFileDescriptor(Uri.parse(key),"r");
    }
}
