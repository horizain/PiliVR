#pragma once
#include "gestures.h"

struct Pointing : Gestures {
    GLuint shader=0;
    GLint ends=-1,pixel=-1,tint=-1,tip=-1;
    void init(){
        shader=program(R"glsl(#version 300 es
precision highp float;
precision highp int;
in vec2 st;
uniform int tip;
uniform vec4 tint;
out vec4 color;
void main(){
    if(tip==0){
        float u=abs(st.y);
        float edge=1.-smoothstep(.55,1.,u);
        float core=1.-smoothstep(.22,.55,u);
        color=vec4(mix(vec3(.004,.015,.04),tint.rgb,core),edge*tint.a*(.40+.55*st.x));
    }else if(tip>=3){
        // A bidirectional arrow follows the corner's diagonal only during resize.
        vec2 v=vec2(st.x,tip==3?st.y:-st.y);
        vec2 p=abs(vec2(v.x+v.y,v.x-v.y)*.70710678);
        float shaft=max(p.x-.80,p.y);
        float head=max(abs(p.x+p.y-.83)*.71,max(.44-p.x,p.y-.38));
        float d=min(shaft,head);
        color=vec4(mix(vec3(1.),vec3(.02),smoothstep(.060,.105,d)),1.-smoothstep(.13,.18,d));
    }else{
        float r=length(st);
        vec3 rgb=mix(vec3(.008,.02,.05),tint.rgb,1.-smoothstep(.69,.83,r));
        rgb=mix(rgb,vec3(1.),1.-smoothstep(.10,.20,r));
        float ring=smoothstep(.39,.56,r)*(1.-smoothstep(.85,1.,r));
        color=vec4(rgb,tint.a*max(ring,1.-smoothstep(.07,.19,r)));
    }
}
)glsl",R"glsl(#version 300 es
precision highp float;
precision highp int;
out vec2 st;
uniform vec4 ends;
uniform vec2 pixel;
uniform int tip;
void main(){
    vec2 t=vec2(float(gl_VertexID&1),float(gl_VertexID>>1));
    vec2 p;
    if(tip==0){
        vec2 dir=(ends.zw-ends.xy)/pixel;
        vec2 side=vec2(-dir.y,dir.x)/max(1.,length(dir));
        st=vec2(t.x,t.y*2.-1.);
        p=mix(ends.xy,ends.zw,t.x)+side*st.y*pixel*3.6;
    }else{
        st=t*2.-1.;
        p=ends.zw+pixel*st*(tip>=3?19.:(tip==2?11.:8.));
    }
    gl_Position=vec4(p,0.,1.);
}
)glsl");
        ends=glGetUniformLocation(shader,"ends");
        pixel=glGetUniformLocation(shader,"pixel");
        tint=glGetUniformLocation(shader,"tint");
        tip=glGetUniformLocation(shader,"tip");
    }
    ~Pointing(){if(shader)glDeleteProgram(shader);}
    void draw(const XrView& v){
        auto q=inverse(v.pose.orientation);
        float l=tanf(v.fov.angleLeft),r=tanf(v.fov.angleRight),b=tanf(v.fov.angleDown),t=tanf(v.fov.angleUp);
        auto project=[&](XrVector3f p){
            return XrVector2f{(2*p.x/-p.z-l-r)/(r-l),(2*p.y/-p.z-b-t)/(t-b)};
        };
        for(int n=0;n<2;n++){
            int idx=n?owner:1-owner;
            const auto& ray=rays[idx];
            if(!ray.visible||(idx!=owner&&(!ray.inside||drag>=0)))continue;
            auto from=rotate(q,add(ray.start,mul(v.pose.position,-1)));
            auto to=rotate(q,add(ray.end,mul(v.pose.position,-1)));
            if(to.z>=-.07f)continue;
            if(from.z>-.06f)from=add(from,mul(add(to,mul(from,-1)),(-.06f-from.z)/(to.z-from.z)));
            auto a=project(from),z=project(to);
            float alpha=(idx==owner&&!stick)?1.f:.48f;
            glEnable(GL_BLEND);
            glBlendFuncSeparate(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA,GL_ONE,GL_ONE_MINUS_SRC_ALPHA);
            glUseProgram(shader);
            glUniform4f(ends,a.x,a.y,z.x,z.y);
            glUniform2f(pixel,2.f/1920,2.f/1920);
            glUniform4f(tint,1.f,1.f,1.f,alpha*(ray.held||grab==idx?1.f:.88f));
            glUniform1i(tip,0);glDrawArrays(GL_TRIANGLE_STRIP,0,4);
            glUniform1i(tip,corner[idx]?corner[idx]:(ray.hit.id||overBar[idx]||grab==idx?2:1));glDrawArrays(GL_TRIANGLE_STRIP,0,4);
            glDisable(GL_BLEND);
        }
    }
};
