#pragma once
#include "layers.h"

// The sky is uploaded once. The compositor changes the view as the wearer
// turns without a fullscreen background pass on every display refresh.
struct Lake {
    int layout=0,faces=0;
    Swap sky[6];
    XrCompositionLayerEquirect2KHR spherical{XR_TYPE_COMPOSITION_LAYER_EQUIRECT2_KHR};
    XrCompositionLayerEquirectKHR classic{XR_TYPE_COMPOSITION_LAYER_EQUIRECT_KHR};
    static XrQuaternionf turn(int i){
        constexpr float w=.7071067812f;
        const XrQuaternionf orientations[]={{0,0,0,1},{0,-w,0,w},{0,1,0,0},{0,w,0,w},{w,0,0,w},{-w,0,0,w}};
        return orientations[i];
    }
    void init(App& app,JNIEnv* env,XrSession session,int mode,bool srgb,uint32_t limit){
        auto cls=env->GetObjectClass(app.activity);
        require(cls!=nullptr,"lake class");
        auto method=env->GetMethodID(cls,"lakeTexture","()Landroid/graphics/Bitmap;");
        app.checkJNI(env);
        env->DeleteLocalRef(cls);
        auto image=env->CallObjectMethod(app.activity,method);
        app.checkJNI(env);
        struct Guard{
            JNIEnv* env;jobject image=nullptr;void* data=nullptr;bool locked=false;GLuint tex=0;GLuint shader=0;
            ~Guard(){
                if(tex)glDeleteTextures(1,&tex);
                if(shader)glDeleteProgram(shader);
                if(locked&&image)AndroidBitmap_unlockPixels(env,image);
                if(image)env->DeleteLocalRef(image);
            }
        } guard{env,image};
        AndroidBitmapInfo info{};
        require(image&&AndroidBitmap_getInfo(env,image,&info)==0&&info.format==ANDROID_BITMAP_FORMAT_RGBA_8888&&
            AndroidBitmap_lockPixels(env,image,&guard.data)==ANDROID_BITMAP_RESULT_SUCCESS,"lake asset");
        guard.locked=true;
        glActiveTexture(GL_TEXTURE0);
        guard.tex=makeTexture(info.width,info.height);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,info.stride/4);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,info.width,info.height,GL_RGBA,GL_UNSIGNED_BYTE,guard.data);
        glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
        AndroidBitmap_unlockPixels(env,image);guard.locked=false;env->DeleteLocalRef(image);guard.image=nullptr;
        auto shader=program(R"glsl(#version 300 es
precision highp float;
in vec2 uv;
uniform highp sampler2D lake;
uniform vec4 rotation;
uniform bool srgb;
uniform bool cube;
out vec4 color;
void main(){
    vec2 st=vec2(uv.x,1.-uv.y);
    if(cube){
        vec3 v=normalize(vec3(uv*2.-1.,-1.));
        vec3 t=2.*cross(rotation.xyz,v);
        vec3 d=v+rotation.w*t+cross(rotation.xyz,t);
        st=vec2(.5+atan(d.x,-d.z)*.159154943,.5-asin(clamp(d.y,-1.,1.))*.318309886);
    }
    st.y=clamp(st.y+.028,0.,1.);
    vec3 rgb=texture(lake,st).rgb;
    // Blend just the wrap seam. The horizon remains level with gravity.
    float dist=min(st.x,1.-st.x);
    rgb=mix(rgb,texture(lake,vec2(1.-st.x,st.y)).rgb,.5*(1.-smoothstep(0.,.028,dist)));
    if(srgb)rgb=mix(rgb/12.92,pow((rgb+.055)/1.055,vec3(2.4)),greaterThan(rgb,vec3(.04045)));
    rgb*=.75;
    color=vec4(rgb,1.);
}
)glsl");
        guard.shader=shader;
        layout=mode;
        faces=mode ? 1 : limit >= 12 ? 6 : 1;
        for(int i=0;i<faces;i++){
            auto& sw=sky[i];
            sw.init(session,mode?int(info.width):768,mode?int(info.height):768,srgb?GL_SRGB8_ALPHA8:GL_RGBA8);
            sw.begin();
            glUseProgram(shader);glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,guard.tex);
            glUniform1i(glGetUniformLocation(shader,"lake"),0);
            glUniform1i(glGetUniformLocation(shader,"cube"),!mode);
            glUniform1i(glGetUniformLocation(shader,"srgb"),srgb);
            const auto q=turn(i);
            glUniform4f(glGetUniformLocation(shader,"rotation"),q.x,q.y,q.z,q.w);
            glDrawArrays(GL_TRIANGLES,0,3);
            sw.end();
        }
        glDeleteProgram(shader);guard.shader=0;
        glDeleteTextures(1,&guard.tex);guard.tex=0;
        glcheck("sky texture");
        LOGI("LAKE format=%d faces=%d source=%ux%u",layout,faces,info.width,info.height);
    }
    void submit(LayerList& layers,XrSpace local,const XrView* eyes){
        XrPosef pose{{0,0,0,1},{0,0,0}};
        if(layout==2){
            spherical.space=local;spherical.eyeVisibility=XR_EYE_VISIBILITY_BOTH;
            spherical.subImage=sky[0].image();spherical.pose=pose;spherical.radius=0;
            spherical.centralHorizontalAngle=6.2831853f;
            spherical.upperVerticalAngle=1.5707963f;spherical.lowerVerticalAngle=-1.5707963f;
            layers.headers[layers.count++]=reinterpret_cast<const XrCompositionLayerBaseHeader*>(&spherical);
        }else if(layout==1){
            classic.space=local;classic.eyeVisibility=XR_EYE_VISIBILITY_BOTH;
            classic.subImage=sky[0].image();classic.pose=pose;classic.radius=0;
            classic.scale={1,1};classic.bias={0,0};
            layers.headers[layers.count++]=reinterpret_cast<const XrCompositionLayerBaseHeader*>(&classic);
        }else{
            auto center=mul(add(eyes[0].pose.position,eyes[1].pose.position),.5f);
            for(int i=0;i<faces;i++){
                pose.orientation=turn(i);
                pose.position=add(center,rotate(pose.orientation,{0,0,-25}));
                layers.quad(local,sky[i],pose,faces>1?50.12f:82.f,XR_EYE_VISIBILITY_BOTH,false);
            }
        }
    }
};
