package dev.pilivr.zipplayer;

import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;
import android.provider.OpenableColumns;
import android.util.Log;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

final class Library {
    static final String DEMO="demo";
    // Full-SBS stills shipped with the player. They stay outside the
    // persisted URI list so installing the app never displaces user files.
    static final String[] SAMPLE_KEYS={
        "sample:06_reference","sample:06_ours",
        "sample:07_reference","sample:07_ours",
        "sample:08_reference","sample:08_ours",
        "sample:09_reference","sample:09_ours",
        "sample:33_reference","sample:33_ours",
        "sample:35_reference","sample:35_ours",
        "sample:36_reference","sample:36_ours"
    };
    // A folder can contain more than the old ten-item recent list. The menu
    // remains virtualized by the gallery, and old entries are still evicted
    // from the tail when this bound is reached.
    static final int CAP=512;
    private static final int MAX_FOLDER_DEPTH=24;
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
        if(DEMO.equals(last)||files.contains(last)||isSample(last)||isPhoto(last))return last;
        return files.isEmpty()?DEMO:files.get(0);
    }
    static boolean isSample(String key){return key!=null&&key.startsWith("sample:");}
    boolean isPhoto(String key){return isSample(key)||key!=null&&prefs.getBoolean("photo."+key,false);}
    static String sampleAsset(String key){
        if(!isSample(key))return null;
        return "samples/"+key.substring("sample:".length())+"_sbs.jpg";
    }
    String title(String key) {
        if(DEMO.equals(key))return "1080P 测试片";
        if(isSample(key)){
            String[] parts=key.substring("sample:".length()).split("_",2);
            String kind=parts.length>1&&"reference".equals(parts[1])?"成品参考":"当前生成";
            return parts[0]+"  "+kind+" SBS";
        }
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
            String name="本地影片";
            try(Cursor c=app.getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
                if(c!=null&&c.moveToFirst()&&!c.isNull(0))name=c.getString(0);
            }
            boolean image=isImage(type,name);
            boolean video=isVideo(type,name);
            if(!image && !video && type!=null && !type.equals("application/octet-stream")
                    && !type.equals("application/x-matroska"))throw new IOException("unsupported media");
            // Validate the URI before storing it. Use the URI directly here so
            // validation does not depend on the preference entry being written.
            if(image){
                try(InputStream in=app.getContentResolver().openInputStream(uri)){
                    if(in==null||in.read()<0)throw new IOException("no file");
                }
            }else{
                try(AssetFileDescriptor fd=app.getContentResolver().openAssetFileDescriptor(uri,"r")){
                    if(fd==null)throw new IOException("no file");
                }
            }
            boolean kept=false;
            if((intent.getFlags()&Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)!=0){
                try{
                    app.getContentResolver().takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    kept=true;
                }catch(SecurityException denied){Log.w(MainActivity.TAG,"Provider only gave temporary access");}
            }
            addEntry(uri,name,image);
            Log.i(MainActivity.TAG,"ADDED slot="+files.indexOf(key)+" persistent="+kept+" type="+type);
            return key;
        }catch(Exception problem){
            Log.e(MainActivity.TAG,"Cannot read selected media "+problem.getClass().getSimpleName());
            return null;
        }
    }

    /** Recursively add supported images and videos below a SAF tree URI. */
    int scanTree(Intent intent) {
        Uri tree=intent==null?null:intent.getData();
        if(tree==null||!"content".equals(tree.getScheme()))return 0;
        try {
            app.getContentResolver().takePersistableUriPermission(tree,
                Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException denied) {
            Log.w(MainActivity.TAG,"Folder permission was temporary");
        }
        final ArrayList<Entry> found=new ArrayList<>();
        final Set<String> seen=new HashSet<>();
        try {
            scan(tree,DocumentsContract.getTreeDocumentId(tree),0,found,seen);
        } catch (Exception problem) {
            Log.e(MainActivity.TAG,"Folder scan failed "+problem.getClass().getSimpleName());
        }
        int added=0;
        synchronized(files) {
            for(Entry entry:found)if(addEntryLocked(entry.uri,entry.name,entry.image))added++;
            saveFilesLocked();
        }
        rememberFolder(tree);
        Log.i(MainActivity.TAG,"FOLDER scanned="+found.size()+" added="+added);
        return added;
    }
    private static final class Entry {
        final Uri uri; final String name; final boolean image;
        Entry(Uri uri,String name,boolean image){this.uri=uri;this.name=name;this.image=image;}
    }
    private void scan(Uri tree,String documentId,int depth,List<Entry> out,Set<String> seen) {
        if(depth>MAX_FOLDER_DEPTH||documentId==null)return;
        Uri children=DocumentsContract.buildChildDocumentsUriUsingTree(tree,documentId);
        String[] columns={DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE};
        try(Cursor cursor=app.getContentResolver().query(children,columns,null,null,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME+" COLLATE NOCASE")) {
            if(cursor==null)return;
            while(cursor.moveToNext()) {
                String id=cursor.getString(0);
                String name=cursor.isNull(1)?"":cursor.getString(1);
                String type=cursor.isNull(2)?null:cursor.getString(2);
                if(id==null)continue;
                Uri child=DocumentsContract.buildDocumentUriUsingTree(tree,id);
                if(!seen.add(child.toString()))continue;
                if(DocumentsContract.Document.MIME_TYPE_DIR.equals(type)) {
                    scan(tree,id,depth+1,out,seen);
                    continue;
                }
                boolean image=isImage(type,name),video=isVideo(type,name);
                if(image||video)out.add(new Entry(child,name,image));
            }
        }
    }
    private boolean isImage(String type,String name) {
        return type!=null&&type.startsWith("image/") || extension(name,
            "jpg","jpeg","png","webp","gif","bmp","heic","heif");
    }
    private boolean isVideo(String type,String name) {
        return type!=null&&type.startsWith("video/") || extension(name,
            "mp4","m4v","mkv","webm","mov","avi","ts","m2ts","3gp");
    }
    private boolean extension(String name,String... values) {
        String lower=name==null?"":name.toLowerCase(Locale.ROOT);
        int dot=lower.lastIndexOf('.');
        if(dot<0)return false;
        String ext=lower.substring(dot+1);
        for(String value:values)if(value.equals(ext))return true;
        return false;
    }
    private void addEntry(Uri uri,String name,boolean image) {
        synchronized(files) {
            addEntryLocked(uri,name,image);
            saveFilesLocked();
        }
    }
    private boolean addEntryLocked(Uri uri,String name,boolean image) {
        String key=uri.toString();
        boolean fresh=!files.contains(key);
        if(fresh) {
            while(files.size()>=CAP) {
                String old=files.remove(files.size()-1);
                prefs.edit().remove("name."+old).remove("time."+old).remove("photo."+old).apply();
                try{app.getContentResolver().releasePersistableUriPermission(Uri.parse(old),Intent.FLAG_GRANT_READ_URI_PERMISSION);}
                catch(SecurityException ignored){}
            }
            files.add(key);
        }
        prefs.edit().putString("name."+key,name==null?"":name)
            .putBoolean("photo."+key,image).apply();
        return fresh;
    }
    private void saveFilesLocked() {
        SharedPreferences.Editor edit=prefs.edit();
        for(int i=0;i<CAP;i++) {
            if(i<files.size())edit.putString("file."+i,files.get(i));
            else edit.remove("file."+i);
        }
        edit.apply();
    }
    private void rememberFolder(Uri tree) {
        String value=tree.toString();
        int count=prefs.getInt("folder.count",0);
        for(int i=0;i<count;i++)if(value.equals(prefs.getString("folder."+i,null)))return;
        prefs.edit().putString("folder."+count,value).putInt("folder.count",count+1).apply();
    }
    AssetFileDescriptor open(String key) throws IOException {
        if(DEMO.equals(key))return app.getAssets().openFd("demo.mp4");
        if(isSample(key)||isPhoto(key))throw new IOException("not a video");
        return app.getContentResolver().openAssetFileDescriptor(Uri.parse(key),"r");
    }
    InputStream openImage(String key) throws IOException {
        String asset=sampleAsset(key);
        if(asset!=null)return app.getAssets().open(asset);
        if(!isPhoto(key))throw new IOException("not an image");
        InputStream in=app.getContentResolver().openInputStream(Uri.parse(key));
        if(in==null)throw new IOException("no image");
        return in;
    }
    Bitmap image(String key) throws IOException {
        BitmapFactory.Options bounds=new BitmapFactory.Options();bounds.inJustDecodeBounds=true;
        try(InputStream in=openImage(key)){BitmapFactory.decodeStream(in,null,bounds);}
        if(bounds.outWidth<=0||bounds.outHeight<=0)throw new IOException("invalid image");
        int sample=1;
        while(bounds.outWidth/sample>2048||bounds.outHeight/sample>1536)sample*=2;
        BitmapFactory.Options options=new BitmapFactory.Options();
        options.inPreferredConfig=Bitmap.Config.ARGB_8888;options.inSampleSize=sample;
        try(InputStream in=openImage(key)){
            Bitmap out=BitmapFactory.decodeStream(in,null,options);
            if(out==null)throw new IOException("decode failed");
            return out;
        }
    }
}
