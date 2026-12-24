package dev.pilivr.zipplayer;

import android.os.Build;
import android.text.Editable;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextWatcher;
import android.util.Log;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.SurfaceView;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;

// A real editor owned by the OpenXR Activity supplies the IME connection.
// The visible text lives on the XR panel, including composing Chinese text.
final class SearchInput {
    private final MainActivity app;
    private final InputMethodManager ime;
    private final EditText editor;
    private final SurfaceView surface;
    private int generation;
    private boolean editing,visible;
    SearchInput(MainActivity owner,SurfaceView view){
        app=owner;surface=view;
        ime=app.getSystemService(InputMethodManager.class);
        FrameLayout host=new FrameLayout(app);
        host.addView(surface,new FrameLayout.LayoutParams(-1,-1));
        surface.setFocusableInTouchMode(true);
        editor=new EditText(app){
            @Override public boolean onKeyPreIme(int code,KeyEvent event){
                if(editing && code==KeyEvent.KEYCODE_BACK){
                    if(event.getAction()==KeyEvent.ACTION_UP)hide();
                    return true;
                }
                return super.onKeyPreIme(code,event);
            }
        };
        editor.setSingleLine(true);
        editor.setInputType(InputType.TYPE_CLASS_TEXT);
        editor.setImeOptions(EditorInfo.IME_ACTION_SEARCH|EditorInfo.IME_FLAG_NO_EXTRACT_UI
                |EditorInfo.IME_FLAG_NO_FULLSCREEN|EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        editor.setFilters(new InputFilter[]{new InputFilter.LengthFilter(96)});
        editor.setHint("输入关键词或 BV 号");
        editor.setBackgroundColor(0);
        editor.setCursorVisible(false);
        editor.setAlpha(0f);
        editor.setFocusableInTouchMode(true);
        editor.setClickable(false);
        editor.setLongClickable(false);
        editor.setImportantForAutofill(EditText.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS);
        editor.setSaveEnabled(false);
        editor.setVisibility(EditText.INVISIBLE);
        editor.addTextChangedListener(new TextWatcher(){
            public void beforeTextChanged(CharSequence s,int start,int count,int after){}
            public void onTextChanged(CharSequence s,int start,int before,int count){}
            public void afterTextChanged(Editable s){
                if(editing && isSearch())app.browser.getUi().type(s.toString());
            }
        });
        editor.setOnEditorActionListener((v,id,e)->{
            if(!editing)return false;
            if(e!=null && e.getKeyCode()==KeyEvent.KEYCODE_ENTER && e.getAction()==KeyEvent.ACTION_UP)return true;
            if(id==EditorInfo.IME_ACTION_SEARCH || id==EditorInfo.IME_ACTION_GO ||
               id==EditorInfo.IME_ACTION_DONE || id==EditorInfo.IME_NULL ||
               (e!=null && e.getKeyCode()==KeyEvent.KEYCODE_ENTER)){
                submit();return true;
            }
            return false;
        });
        host.addView(editor,new FrameLayout.LayoutParams(-1,96,Gravity.TOP|Gravity.CENTER_HORIZONTAL));
        if(Build.VERSION.SDK_INT>=30)host.setOnApplyWindowInsetsListener((v,insets)->{
            boolean shown=insets.isVisible(WindowInsets.Type.ime());
            if(editing && visible && !shown)hide();
            visible=shown;
            return v.onApplyWindowInsets(insets);
        });
        app.setContentView(host);
        surface.requestFocus();
    }
    private boolean isSearch(){
        return !app.dead && app.browsing() && app.browser.getUi().getPage().getRoute()==Route.SEARCH;
    }
    boolean shown(){return editing;}
    boolean isEditing(){return editing;}
    void show(){
        if(!isSearch())return;
        if(editing)hide();
        int ticket=++generation;
        editor.setText(app.browser.searchValue());
        editor.setSelection(editor.length());
        editor.setVisibility(EditText.VISIBLE);
        editing=true;
        boolean focus=editor.requestFocus();
        editor.post(()->{
            if(!editing || ticket!=generation || !isSearch())return;
            boolean requested=false;
            try {
                requested=focus && ime!=null && ime.showSoftInput(editor,InputMethodManager.SHOW_IMPLICIT);
                if(Build.VERSION.SDK_INT>=30){
                    WindowInsetsController ctrl=editor.getWindowInsetsController();
                    if(ctrl!=null)ctrl.show(WindowInsets.Type.ime());
                }
            }catch(RuntimeException ignored){}
            Log.i(MainActivity.TAG,"IME inline focus="+focus+" requested="+requested);
            if(!requested)editor.postDelayed(()->{
                if(editing && ticket==generation && !visible && app.focused && isSearch() &&
                        (ime==null || !ime.isActive(editor))){
                    hide();app.message("系统键盘未打开，可用下方手柄键盘");
                }
            },1200);
        });
    }
    void submit(){
        if(!editing)return;
        String text=editor.getText().toString().trim();
        hide();
        if(isSearch())app.browser.result(text);
    }
    boolean hide(){
        if(!editing)return false;
        editing=false;visible=false;++generation;
        if(ime!=null)ime.hideSoftInputFromWindow(editor.getWindowToken(),0);
        editor.clearFocus();editor.setVisibility(EditText.INVISIBLE);
        surface.requestFocus();
        editor.setText("");
        Log.i(MainActivity.TAG,"IME inline closed");
        return true;
    }
    void sync(){if(editing && !isSearch())hide();}
}
