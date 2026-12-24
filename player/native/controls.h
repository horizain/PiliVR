#pragma once
#include "common.h"

struct Controls {
    App& app;
    JNIEnv* env;
    XrInstance inst;
    XrSession session;
    XrActionSet set{};
    XrAction confirm{},back{},menu{},ok{},stick{},click{},aim{},grip{};
    XrPath hands[2]{};
    XrSpace spaces[2]{};
    struct Hand {
        XrPosef pose{};
        bool valid=false,press=false,held=false,squeeze=false,squeezeStart=false;
        XrVector2f move{};
    } hand[2];
    int direction=0;
    bool mapped=false;
    Clock::time_point repeat{};
    XrPath path(const std::string& s){
        XrPath p;XR(xrStringToPath(inst,s.c_str(),&p));return p;
    }
    XrAction action(const char* name,XrActionType type=XR_ACTION_TYPE_BOOLEAN_INPUT,bool separate=false){
        XrActionCreateInfo f{XR_TYPE_ACTION_CREATE_INFO};
        snprintf(f.actionName,sizeof(f.actionName),"%s",name);
        snprintf(f.localizedActionName,sizeof(f.localizedActionName),"%s",name);
        f.actionType=type;
        if(separate){f.countSubactionPaths=2;f.subactionPaths=hands;}
        XrAction result;XR(xrCreateAction(set,&f,&result));return result;
    }
    void suggest(const char* profile,bool simple=false) {
        std::vector<XrActionSuggestedBinding> items;
        auto bind=[&](XrAction action,const std::string& key){ items.push_back({action,path("/user/hand/"+key)}); };
        if(!simple){
            bind(confirm,"right/input/a/click");bind(back,"right/input/b/click");
            bind(confirm,"left/input/x/click");bind(back,"left/input/y/click");
            bind(menu,"left/input/menu/click");
        }
        for(std::string hand:{"left","right"}) {
            bind(aim,hand+"/input/aim/pose");
            if(simple){
                bind(ok,hand+"/input/select/click");
                bind(menu,hand+"/input/menu/click");
            } else {
                bind(ok,hand+"/input/trigger/value");
                bind(stick,hand+"/input/thumbstick");
                bind(click,hand+"/input/thumbstick/click");
                bind(grip,hand+(strstr(profile,"oculus")?"/input/squeeze/value":"/input/squeeze/click"));
            }
        }
        XrInteractionProfileSuggestedBinding p{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        p.interactionProfile=path(profile);
        p.countSuggestedBindings=uint32_t(items.size());p.suggestedBindings=items.data();
        auto r=xrSuggestInteractionProfileBindings(inst,&p);
        LOGI("BIND %s %d",profile,r);
        if(XR_FAILED(r)&&!simple){
            // Some older runtimes reserve Menu. Keep all other inputs.
            items.erase(std::remove_if(items.begin(),items.end(),[&](const auto& t){return t.action==menu;}),items.end());
            p.countSuggestedBindings=uint32_t(items.size());
            r=xrSuggestInteractionProfileBindings(inst,&p);
            LOGI("BIND no-menu %s %d",profile,r);
        }
    }
    Controls(App& app,JNIEnv* env,XrInstance inst,XrSession session,bool bd,bool ultra):
        app(app),env(env),inst(inst),session(session) {
        XrActionSetCreateInfo info{XR_TYPE_ACTION_SET_CREATE_INFO};
        strcpy(info.actionSetName,"player");strcpy(info.localizedActionSetName,"Player");
        XR(xrCreateActionSet(inst,&info,&set));
        hands[0]=path("/user/hand/left");hands[1]=path("/user/hand/right");
        confirm=action("confirm");back=action("back");menu=action("media_menu");
        ok=action("select",XR_ACTION_TYPE_BOOLEAN_INPUT,true);
        click=action("pointer_click",XR_ACTION_TYPE_BOOLEAN_INPUT,true);
        aim=action("aim",XR_ACTION_TYPE_POSE_INPUT,true);grip=action("grab",XR_ACTION_TYPE_BOOLEAN_INPUT,true);
        stick=action("navigate",XR_ACTION_TYPE_VECTOR2F_INPUT,true);
        if(ultra) suggest("/interaction_profiles/bytedance/pico4s_controller");
        if(bd) suggest("/interaction_profiles/bytedance/pico4_controller");
        suggest("/interaction_profiles/oculus/touch_controller");
        suggest("/interaction_profiles/khr/simple_controller",true);
        XrSessionActionSetsAttachInfo ai{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
        ai.countActionSets=1;ai.actionSets=&set;
        XR(xrAttachSessionActionSets(session,&ai));
        for(int i=0;i<2;i++){
            XrActionSpaceCreateInfo info{XR_TYPE_ACTION_SPACE_CREATE_INFO};
            info.action=aim;info.subactionPath=hands[i];info.poseInActionSpace.orientation.w=1.f;
            XR(xrCreateActionSpace(session,&info,&spaces[i]));
        }
    }
    ~Controls(){
        for(auto space:spaces)if(space)xrDestroySpace(space);
        if(set)xrDestroyActionSet(set);
    }
    void profile(){
        for(const char* hand:{"/user/hand/left","/user/hand/right"}){
            XrInteractionProfileState profile{XR_TYPE_INTERACTION_PROFILE_STATE};
            if(XR_FAILED(xrGetCurrentInteractionProfile(session,path(hand),&profile)))continue;
            char value[256]="inactive";uint32_t n=0;
            if(profile.interactionProfile)
                xrPathToString(inst,profile.interactionProfile,sizeof(value),&n,value);
            LOGI("PROFILE %s %s",hand,value);
        }
        auto count=[&](XrAction a){
            XrBoundSourcesForActionEnumerateInfo info{XR_TYPE_BOUND_SOURCES_FOR_ACTION_ENUMERATE_INFO};
            info.action=a;
            uint32_t n=0;
            return XR_SUCCEEDED(xrEnumerateBoundSourcesForAction(session,&info,0,&n,nullptr))?int(n):-1;
        };
        LOGI("SOURCES confirm=%d back=%d menu=%d click=%d trigger=%d move=%d aim=%d grip=%d",count(confirm),count(back),count(menu),count(click),count(ok),count(stick),count(aim),count(grip));
    }
    bool pressed(XrAction action){
        XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
        info.action=action;
        XrActionStateBoolean value{XR_TYPE_ACTION_STATE_BOOLEAN};
        return XR_SUCCEEDED(xrGetActionStateBoolean(session,&info,&value)) &&
            value.isActive && value.changedSinceLastSync && value.currentState;
    }
    void send(int cmd){
        env->CallVoidMethod(app.activity,app.command,jint(cmd));
        app.checkJNI(env);
    }
    void pointer(int kind,int id,int x,int phase){
        env->CallVoidMethod(app.activity,app.pointer,jint(kind),jint(id),jint(x),jint(phase));
        app.checkJNI(env);
    }
    void clear(){
        for(auto& h:hand)h={};
        direction=0;
    }
    void poll(XrSpace local,XrTime when,int kind){
        XrActiveActionSet active{set,XR_NULL_PATH};
        XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO};
        sync.countActiveActionSets=1;sync.activeActionSets=&active;
        auto result=xrSyncActions(session,&sync);
        if(!mapped||XR_FAILED(result)){
            LOGI("INPUT xrSyncActions=%d",result);
            mapped=true;
        }
        if(result!=XR_SUCCESS){clear();return;}
        if(pressed(back))send(MENU);
        else if(pressed(menu))send(APP_MENU);
        else if(pressed(confirm))send(CONFIRM);
        for(int i=0;i<2;i++){
            auto& h=hand[i];
            XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
            info.action=ok;info.subactionPath=hands[i];
            XrActionStateBoolean trigger{XR_TYPE_ACTION_STATE_BOOLEAN};
            bool triggerOn=XR_SUCCEEDED(xrGetActionStateBoolean(session,&info,&trigger))&&trigger.isActive&&trigger.currentState;
            info.action=click;
            XrActionStateBoolean thumb{XR_TYPE_ACTION_STATE_BOOLEAN};
            bool thumbOn=XR_SUCCEEDED(xrGetActionStateBoolean(session,&info,&thumb))&&thumb.isActive&&thumb.currentState;
            h.press=!h.held&&((triggerOn&&trigger.changedSinceLastSync)||(thumbOn&&thumb.changedSinceLastSync));
            h.held=triggerOn||thumbOn;
            info.action=grip;
            XrActionStateBoolean squeeze{XR_TYPE_ACTION_STATE_BOOLEAN};
            h.squeeze=XR_SUCCEEDED(xrGetActionStateBoolean(session,&info,&squeeze))&&squeeze.isActive&&squeeze.currentState;
            h.squeezeStart=h.squeeze&&squeeze.changedSinceLastSync;
            info.action=stick;
            XrActionStateVector2f analog{XR_TYPE_ACTION_STATE_VECTOR2F};
            h.move=XR_SUCCEEDED(xrGetActionStateVector2f(session,&info,&analog))&&analog.isActive?
                analog.currentState:XrVector2f{};
            info.action=aim;
            XrActionStatePose pose{XR_TYPE_ACTION_STATE_POSE};
            XrSpaceLocation location{XR_TYPE_SPACE_LOCATION};
            constexpr auto valid=XR_SPACE_LOCATION_POSITION_VALID_BIT|XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
            bool okPose=XR_SUCCEEDED(xrGetActionStatePose(session,&info,&pose))&&pose.isActive&&
                XR_SUCCEEDED(xrLocateSpace(spaces[i],local,when,&location))&&(location.locationFlags&valid)==valid;
            if(h.valid!=okPose)LOGI("AIM hand=%d valid=%d",i,okPose);
            h.valid=okPose;
            if(h.valid)h.pose=location.pose;
        }
        int dir=0;
        bool grabbing=hand[0].squeeze||hand[1].squeeze||hand[0].held||hand[1].held;
        for(int i=0;i<2 && !grabbing && !dir;++i){
            float h=hand[i].move.x,v=hand[i].move.y;
            float threshold=direction?.42f:.72f;
            if(std::abs(h)>std::abs(v)&&std::abs(h)>threshold)dir=h>0?RIGHT:LEFT;
            else if(!isBrowseKind(kind) && !isTheaterKind(kind) && std::abs(v)>threshold)dir=v>0?UP:DOWN;
        }
        auto now=Clock::now();
        if(dir && (dir!=direction || now>=repeat)){
            send(dir);
            repeat=now+(dir!=direction?550ms:240ms);
        }
        direction=dir;
    }
};
