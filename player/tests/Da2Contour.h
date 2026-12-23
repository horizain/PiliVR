#pragma once
// Host experiment. Replay the player's remap from its untouched pass-7 buffers.
// This leaves both production paths and the reference R16F texture unchanged.
struct ContourProbe {
    static constexpr int W=960,H=540;
    int mode=-1,slot=0;
    GLuint texture=0,program=0,low=0,scratch=0,upper=0,surface=0,history[2]{};
    float* capture=nullptr;
    bool valid=false;

    ~ContourProbe(){
        if(mode<0) return;
        const GLuint buffers[]={low,scratch,upper,surface,history[0],history[1]};
        glDeleteBuffers(6,buffers);
        glDeleteTextures(1,&texture);
        glDeleteProgram(program);
    }

    void init(int choice,float* output){
        mode=choice;
        capture=output;
        if(!mode) return;
        texture=makeTexture(W,H,GL_R16F);
        DisparityGpu::allocBuf(upper,W*H*sizeof(float));
        DisparityGpu::allocBuf(surface,W*H*sizeof(float));
        for(auto& b:history) DisparityGpu::allocBuf(b,mode==3 ? W*H*4*sizeof(float) : 16);
        program=DisparityGpu::compileCompute(R"glsl(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(std430,binding=0) readonly buffer Low { float inputD[]; };
layout(std430,binding=1) readonly buffer Prev { vec4 prev[]; };
layout(std430,binding=2) writeonly buffer Cur { vec4 cur[]; };
layout(std430,binding=3) writeonly buffer Top { float topD[]; };
layout(std430,binding=4) writeonly buffer Bottom { float botD[]; };
uniform highp sampler2D movie;
uniform int mode,hasPrev;
const ivec2 size=ivec2(960,540);
const ivec2 grid=ivec2(448,252);

// p is in high resolution pixel centres. Hardware linear sampling on a
// 1920x1080 source gives the 2x2 mean without an intermediate RGB copy.
vec3 guide(vec2 p){
    return textureLod(movie,(p+.5)/vec2(size),0.).rgb;
}
float depthAt(vec2 p){
    vec2 q=clamp((p+.5)*vec2(grid)/vec2(size)-.5,vec2(0.),vec2(grid-1));
    ivec2 a=ivec2(q), b=min(a+1,grid-1);
    vec2 t=fract(q);
    return mix(mix(inputD[a.y*grid.x+a.x],inputD[a.y*grid.x+b.x],t.x),
               mix(inputD[b.y*grid.x+a.x],inputD[b.y*grid.x+b.x],t.x),t.y);
}
vec4 old(ivec2 p){
    p=clamp(p,ivec2(0),size-1);
    return prev[p.y*size.x+p.x];
}
float sq(vec3 d){return dot(d,d);}

void main(){
    ivec2 xy=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(xy,size))) return;
    int i=xy.y*size.x+xy.x;
    vec2 p=vec2(xy);
    float d=depthAt(p);
    vec3 c=guide(p);
    if(mode>=2){
        // Select the normal from the depth field. A printed texture or
        // subtitle on an otherwise flat surface cannot create new relief.
        vec2 g=vec2(depthAt(p+vec2(4,0))-depthAt(p-vec2(4,0)),
                    depthAt(p+vec2(0,4))-depthAt(p-vec2(0,4)));
        float mag=length(g);
        if(mag>.012){
            vec2 n=g/mag;
            vec2 r=5.*n;
            float a=depthAt(p-r),b=depthAt(p+r);
            vec3 left=guide(p-r),right=guide(p+r),axis=right-left;
            float power=sq(axis);
            float t=clamp(dot(c-left,axis)/max(power,.0001),0.,1.);
            float trust=smoothstep(.012,.06,mag)*smoothstep(.02,.075,b-a)
                       *smoothstep(.004,.04,power)
                       *(1.-smoothstep(.003,.036,sq(c-mix(left,right,t))));
            // Limit how far the edge can move, including on specular surfaces.
            d+=trust*clamp(mix(a,b,t)-d,-.095,.095);

            if(mode==3 && hasPrev!=0 && trust>.04 && prev[i].a!=d){
                // A straight silhouette constrains motion along its normal.
                // Match BOTH sides so a newly uncovered background cannot
                // borrow the foreground just because the middle pixel matches.
                ivec2 side=ivec2(round(r));
                // Match on the same integer lattice as the history. Comparing
                // subpixel guides with rounded neighbours moves frozen edges.
                vec3 ml=guide(vec2(clamp(xy-side,ivec2(0),size-1)));
                vec3 mr=guide(vec2(clamp(xy+side,ivec2(0),size-1)));
                float best=1.e6,prior=d;
                for(int k=-16;k<=16;k++){
                    ivec2 q=xy+ivec2(round(float(k)*n));
                    if(k!=0 && (any(lessThan(q,abs(side)))||any(greaterThanEqual(q,size-abs(side))))) continue;
                    vec4 h=old(q);
                    float err=sq(h.rgb-c)+.5*(sq(old(q-side).rgb-ml)+sq(old(q+side).rgb-mr));
                    err+=.000004*float(k*k);
                    if(err<best){best=err;prior=h.a;}
                }
                float keep=.7*trust*(1.-smoothstep(.003,.03,best))
                          *(1.-smoothstep(.04,.105,abs(prior-d)));
                d+=keep*clamp(prior-d,-.045,.045);
            }
        }
    }
    if(mode==3) cur[i]=vec4(c,d);
    topD[i]=d;
    botD[i]=d;
}
)glsl","contour");
        require(program!=0,"Contour shader failed");
    }

    static void bind(GLuint index,GLuint buffer){
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER,index,buffer);
    }
    static void dispatch(int x,int y){
        glDispatchCompute(x,y,1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    void read(GLuint buffer,int count){
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buffer);
        auto bytes=GLsizeiptr(count*sizeof(float));
        auto ptr=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,bytes,GL_MAP_READ_BIT);
        require(ptr,"Contour capture failed");
        std::memcpy(capture,ptr,bytes);
        require(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER),"Contour capture invalidated");
    }
    void run(DisparityGpu& gpu,GLuint rgb,float shift,bool reset){
        const int w=gpu.allocW,h=gpu.allocH;
        if(!low){
            DisparityGpu::allocBuf(low,w*h*sizeof(float));
            DisparityGpu::allocBuf(scratch,w*h*sizeof(float));
        }
        // Uniform values are retained from the immediately preceding run().
        glUseProgram(gpu.pReliefRemap);
        bind(0,gpu.bClean);bind(1,gpu.bUpper);bind(2,scratch);bind(3,low);
        dispatch((w+7)/8,(h+7)/8);
        if(!mode){
            read(low,w*h);
            return;
        }
        glUseProgram(program);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,rgb);
        glUniform1i(glGetUniformLocation(program,"movie"),0);
        glUniform1i(glGetUniformLocation(program,"mode"),mode);
        glUniform1i(glGetUniformLocation(program,"hasPrev"),valid&&!reset);
        bind(0,low);bind(1,history[slot]);bind(2,history[1-slot]);
        bind(3,upper);bind(4,surface);
        dispatch((W+7)/8,(H+7)/8);
        valid=true;
        slot=1-slot;
        read(surface,W*H);

        // Apply the exact production envelope shaders at the new texel pitch.
        const float dx=std::min(Disparity::kLipDx,Disparity::kLipDxShift*shift)/(shift*W);
        const float dy=std::min(Disparity::kLipDy,Disparity::kLipDyShift*shift)/(shift*H*(16.f/9));
        bind(0,upper);bind(1,surface);
        auto setup=[&](GLuint shader,const DisparityGpu::ProgLoc& loc){
            glUseProgram(shader);
            glUniform1i(loc.uW,W);glUniform1i(loc.uH,H);
            glUniform1f(loc.uExtra1,dx);
        };
        setup(gpu.pLipH,gpu.lLipH);
        dispatch((H+63)/64,1);
        setup(gpu.pLipV,gpu.lLipV);
        glUniform1f(gpu.lLipV.uExtra2,dy);
        dispatch((W+63)/64,1);
        glMemoryBarrier(GL_PIXEL_BUFFER_BARRIER_BIT);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER,surface);
        glBindTexture(GL_TEXTURE_2D,texture);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,W,H,GL_RED,GL_FLOAT,nullptr);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
        glcheck("contour");
    }
};
