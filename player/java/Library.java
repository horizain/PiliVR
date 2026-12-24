package dev.pilivr.zipplayer;

import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;
import android.provider.OpenableColumns;
import android.util.Log;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

final class Library {
    static final String DEMO="demo";
    static final int CAP=512;
    private static final int MAX_FOLDER_DEPTH=24;
    final Context app;
    final SharedPreferences prefs;
    final ArrayList<String> files=new ArrayList<>();
    Library(Context app) {
        this.app=app;
        prefs=app.getSharedPreferences("cinema",Context.MODE_PRIVATE);
        boolean compact=false;
        Set<String> photoKeys=new HashSet<>();
        SharedPreferences.Editor cleanup=prefs.edit();
        for(Map.Entry<String,?> entry:prefs.getAll().entrySet()) {
            String key=entry.getKey();
            if(key.startsWith("photo.")) {
                if(Boolean.TRUE.equals(entry.getValue()))photoKeys.add(key.substring("photo.".length()));
                cleanup.remove(key);
                compact=true;
            }
        }
        cleanup.apply();
        for(int i=0;i<CAP;i++) {
            String key=prefs.getString("file."+i,null);
            if(key==null)continue;
            if(key.startsWith("sample:")||photoKeys.contains(key)||files.contains(key)) {
                compact=true;
                continue;
            }
            files.add(key);
        }
        if(compact) {
            synchronized(files) { saveFilesLocked(); }
        }
        String last=prefs.getString("last",null);
        if(last!=null&&last.startsWith("sample:"))prefs.edit().remove("last").apply();
    }
    String last() {
        String last=prefs.getString("last",null);
        synchronized(files) {
            if(DEMO.equals(last)||files.contains(last))return last;
            return files.isEmpty()?DEMO:files.get(0);
        }
    }
    List<String> snapshotFiles() {
        synchronized(files) { return new ArrayList<>(files); }
    }
    int fileCount() {
        synchronized(files) { return files.size(); }
    }
    boolean containsFile(String key) {
        synchronized(files) { return files.contains(key); }
    }
    int indexOfFile(String key) {
        synchronized(files) { return files.indexOf(key); }
    }
    String fileAt(int index) {
        synchronized(files) {
            return index>=0&&index<files.size()?files.get(index):null;
        }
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
        if(intent==null)return null;
        if(intent.getData()!=null)return addUri(intent.getData(),intent.getFlags());
        ClipData clip=intent.getClipData();
        if(clip!=null&&clip.getItemCount()>0&&clip.getItemAt(0)!=null) {
            return addUri(clip.getItemAt(0).getUri(),intent.getFlags());
        }
        return null;
    }
    int addMultiple(Intent data) {
        if(data==null)return 0;
        int added=0;
        ClipData clip=data.getClipData();
        if(clip!=null){
            Set<String> seen=new HashSet<>();
            for(int i=0;i<clip.getItemCount();i++){
                ClipData.Item item=clip.getItemAt(i);
                Uri uri=item==null?null:item.getUri();
                if(uri!=null&&seen.add(uri.toString())&&addUri(uri,data.getFlags())!=null)added++;
            }
        }else if(data.getData()!=null){
            if(add(data)!=null)added++;
        }
        return added;
    }
    private String addUri(Uri uri,int flags) {
        if(uri==null||!"content".equals(uri.getScheme()))return null;
        String key=uri.toString();
        try {
            String type=app.getContentResolver().getType(uri);
            String name="本地影片";
            try(Cursor c=app.getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
                if(c!=null&&c.moveToFirst()&&!c.isNull(0))name=c.getString(0);
            }
            if(!isVideo(type,name))throw new IOException("unsupported media");
            try(AssetFileDescriptor fd=app.getContentResolver().openAssetFileDescriptor(uri,"r")){
                if(fd==null)throw new IOException("no file");
            }
            boolean kept=false;
            if((flags&Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION)!=0){
                try{
                    app.getContentResolver().takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    kept=true;
                }catch(SecurityException denied){Log.w(MainActivity.TAG,"Provider only gave temporary access");}
            }
            addEntry(uri,name);
            Log.i(MainActivity.TAG,"ADDED slot="+indexOfFile(key)+" persistent="+kept+" type="+type);
            return key;
        }catch(Exception problem){
            Log.e(MainActivity.TAG,"Cannot read selected video "+problem.getClass().getSimpleName());
            return null;
        }
    }

    static final class FolderInfo {
        public final String id,name;
        public final List<String> videoIds;
        FolderInfo(String id,String name,List<String> videoIds){
            this.id=id;this.name=name;this.videoIds=videoIds;
        }
    }
    /** Recursively add supported videos below a SAF tree URI. */
    int scanTree(Intent intent) {
        Uri tree=intent==null?null:intent.getData();
        if(tree==null||!"content".equals(tree.getScheme()))return 0;
        return scanFolder(tree,false);
    }
    private int scanFolder(Uri tree,boolean rescan) {
        String treeUri=tree.toString();
        try {
            app.getContentResolver().takePersistableUriPermission(tree,
                Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException denied) {
            Log.w(MainActivity.TAG,"Folder permission was temporary");
        }
        String folderName=queryTreeName(tree);
        final ArrayList<Entry> found=new ArrayList<>();
        final Set<String> seen=new HashSet<>();
        boolean ok=false;
        try {
            scan(tree,DocumentsContract.getTreeDocumentId(tree),0,found,seen);
            ok=true;
        } catch (Exception problem) {
            Log.e(MainActivity.TAG,"Folder scan failed "+problem.getClass().getSimpleName());
        }
        int added=0;
        synchronized(files) {
            if(ok) {
                Set<String> current=new HashSet<>();
                for(Entry entry:found)current.add(entry.uri.toString());
                if(rescan) {
                    SharedPreferences.Editor edit=prefs.edit();
                    for(int i=files.size()-1;i>=0;i--) {
                        String key=files.get(i);
                        if(!treeUri.equals(prefs.getString("file.folder."+key,null))||current.contains(key))continue;
                        files.remove(i);
                        edit.remove("name."+key).remove("time."+key).remove("file.folder."+key);
                        try{app.getContentResolver().releasePersistableUriPermission(Uri.parse(key),Intent.FLAG_GRANT_READ_URI_PERMISSION);}
                        catch(SecurityException ignored){}
                    }
                    edit.apply();
                }
                for(Entry entry:found)if(addEntryLocked(entry.uri,entry.name,treeUri))added++;
                rememberFolderLocked(tree,folderName);
                saveFilesLocked();
            }
        }
        Log.i(MainActivity.TAG,"FOLDER scanned="+found.size()+" added="+added);
        return ok?(rescan?found.size():added):0;
    }
    int rescanAllFolders() {
        ArrayList<Uri> trees=new ArrayList<>();
        int count=prefs.getInt("folder.count",0);
        for(int i=0;i<count;i++){
            String uri=prefs.getString("folder."+i,null);
            if(uri!=null&&!uri.isEmpty())trees.add(Uri.parse(uri));
        }
        int total=0;
        for(Uri tree:trees){
            try{
                total+=scanFolder(tree,true);
            }catch(Exception problem){
                Log.w(MainActivity.TAG,"Folder rescan failed "+problem.getClass().getSimpleName());
            }
        }
        return total;
    }
    boolean removeFolder(String treeUri) {
        if(treeUri==null)return false;
        try {
            app.getContentResolver().releasePersistableUriPermission(Uri.parse(treeUri),
                Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (Exception ignored) {}
        synchronized(files) {
            int count=prefs.getInt("folder.count",0);
            ArrayList<String> kept=new ArrayList<>();
            boolean removed=false;
            for(int i=0;i<count;i++){
                String value=prefs.getString("folder."+i,null);
                if(treeUri.equals(value)){removed=true;continue;}
                if(value!=null)kept.add(value);
            }
            SharedPreferences.Editor edit=prefs.edit();
            for(int i=0;i<kept.size();i++)edit.putString("folder."+i,kept.get(i));
            for(int i=kept.size();i<count;i++)edit.remove("folder."+i);
            edit.putInt("folder.count",kept.size());
            edit.remove("folder.name."+treeUri);
            for(String key:files){
                if(treeUri.equals(prefs.getString("file.folder."+key,null)))edit.remove("file.folder."+key);
            }
            edit.apply();
            return removed;
        }
    }
    List<FolderInfo> snapshotFolders() {
        synchronized(files) {
            ArrayList<FolderInfo> out=new ArrayList<>();
            int count=prefs.getInt("folder.count",0);
            for(int i=0;i<count;i++){
                String id=prefs.getString("folder."+i,null);
                if(id==null||id.isEmpty())continue;
                String name=prefs.getString("folder.name."+id,null);
                if(name==null||name.isEmpty()){
                    String decoded=Uri.decode(id);
                    if(decoded==null)decoded=id;
                    int colon=decoded.lastIndexOf(':');
                    name=colon>=0&&colon+1<decoded.length()?decoded.substring(colon+1):decoded;
                }
                ArrayList<String> ids=new ArrayList<>();
                for(String key:files)if(id.equals(prefs.getString("file.folder."+key,null)))ids.add(key);
                out.add(new FolderInfo(id,name,ids));
            }
            ArrayList<String> ungrouped=new ArrayList<>();
            for(String key:files){
                if(DEMO.equals(key))continue;
                String folderId=prefs.getString("file.folder."+key,null);
                if(folderId==null||folderId.isEmpty())ungrouped.add(key);
            }
            if(!ungrouped.isEmpty())out.add(new FolderInfo("ungrouped","全部",ungrouped));
            return out;
        }
    }
    String folderIdOf(String key) {
        if(key==null)return "";
        String id=prefs.getString("file.folder."+key,"");
        return id==null?"":id;
    }
    String folderNameOf(String key) {
        String id=folderIdOf(key);
        if(id.isEmpty())return "";
        String name=prefs.getString("folder.name."+id,"");
        return name==null?"":name;
    }
    private String queryTreeName(Uri tree) {
        try {
            String treeDocId=DocumentsContract.getTreeDocumentId(tree);
            if(treeDocId!=null&&!treeDocId.isEmpty()){
                Uri doc=DocumentsContract.buildDocumentUriUsingTree(tree,treeDocId);
                try(Cursor c=app.getContentResolver().query(doc,
                        new String[]{DocumentsContract.Document.COLUMN_DISPLAY_NAME},null,null,null)){
                    if(c!=null&&c.moveToFirst()&&!c.isNull(0)){
                        String name=c.getString(0);
                        if(name!=null&&!name.isEmpty())return name;
                    }
                }
                String tail=treeDocId;
                int colon=tail.lastIndexOf(':');
                if(colon>=0&&colon+1<tail.length())tail=tail.substring(colon+1);
                int slash=tail.lastIndexOf('/');
                if(slash>=0&&slash+1<tail.length())tail=tail.substring(slash+1);
                tail=Uri.decode(tail);
                if(tail!=null&&!tail.isEmpty())return tail;
            }
        } catch (Exception ignored) {}
        return "本地文件夹";
    }
    private static final class Entry {
        final Uri uri; final String name;
        Entry(Uri uri,String name){this.uri=uri;this.name=name;}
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
                if(isVideo(type,name))out.add(new Entry(child,name));
            }
        }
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
    private void addEntry(Uri uri,String name) {
        synchronized(files) {
            addEntryLocked(uri,name,null);
            saveFilesLocked();
        }
    }
    private boolean addEntryLocked(Uri uri,String name,String folderId) {
        String key=uri.toString();
        boolean fresh=!files.contains(key);
        if(fresh) {
            while(files.size()>=CAP) {
                String old=files.remove(files.size()-1);
                prefs.edit().remove("name."+old).remove("time."+old)
                    .remove("file.folder."+old).apply();
                try{app.getContentResolver().releasePersistableUriPermission(Uri.parse(old),Intent.FLAG_GRANT_READ_URI_PERMISSION);}
                catch(SecurityException ignored){}
            }
            files.add(0,key);
        }
        SharedPreferences.Editor edit=prefs.edit().putString("name."+key,name==null?"":name);
        if(folderId!=null)edit.putString("file.folder."+key,folderId);
        edit.apply();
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
    private void rememberFolderLocked(Uri tree,String folderName) {
        String value=tree.toString();
        int count=prefs.getInt("folder.count",0);
        boolean exists=false;
        for(int i=0;i<count;i++)if(value.equals(prefs.getString("folder."+i,null))){exists=true;break;}
        SharedPreferences.Editor edit=prefs.edit();
        if(!exists)edit.putString("folder."+count,value).putInt("folder.count",count+1);
        if(folderName!=null)edit.putString("folder.name."+value,folderName);
        edit.apply();
    }
    AssetFileDescriptor open(String key) throws IOException {
        if(DEMO.equals(key))return app.getAssets().openFd("demo.mp4");
        return app.getContentResolver().openAssetFileDescriptor(Uri.parse(key),"r");
    }
}
