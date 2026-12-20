#include "../native/disparity.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
int main(){
  for(float space: {.75f,1.f,1.15f,1.35f}){
    float prev=-1;
    for(int i=0;i<=10000;i++){
      float d=Disparity::remap(i/10000.f,space);
      assert(std::isfinite(d)&&d>=0.f&&d<=1.f&&d>=prev);
      prev=d;
    }
    assert(Disparity::remap(.5f,space)>.5f);
    assert(std::abs(Disparity::remap(0.f,space)-.5f)<1e-6f);
    assert(std::abs(Disparity::remap(1.f,space)-1.f)<1e-6f);
  }
  assert(std::abs(Disparity::remap(.72f,1.35f)-Disparity::remap(.72f,1.f))<1e-6f);
  assert(std::abs(Disparity::remap(.9f,1.35f)-Disparity::remap(.9f,1.f))<1e-6f);
  // The depth-map preview undoes the fixed remap() curve on 3D frames.
  for(float space: {.75f,1.f,1.35f})for(int i=0;i<=10000;i+=97){
    float t=i/10000.f;
    assert(std::abs(Disparity::unmap(Disparity::remap(t,space),space)-t)<2e-3f);
  }
  Disparity d; std::vector<float> z(384*224,0.f);
  for(float space: {.75f,1.f,1.35f}){ auto out=d.prepare(z.data(),384,224,.01f,16.f/9,space); for(float v:std::vector<float>(out,out+384*224)) assert(v==.5f); }
  std::cout<<"PASS monotone spaceDepth 75..135, fixed screen endpoints, total shift gain\n";
}
