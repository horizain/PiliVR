# Depth Optimization Roadmap

## Release gate
- TUM held-out order accuracy >= original + 3 percentage points
- Dance held-out boundary error <= original * 0.85
- Dance temporal flicker <= original
- No-regression on pedestrian, sunflower, rush-hour edge tests
- PICO 4 Ultra 25 fps sustained playback, P95 processing within frame budget
- ncnn FP16 graphs identical in topology to baseline and reversible packaging

## Training ladder
1. Teacher ensemble
   - Depth Anything V2 Large
   - DA3 Small or another independent teacher
   - confidence-weighted median, disagreement mask
2. Multi-scale distillation
   - 320x192, 384x224, 512x288 crops
   - full-frame structure loss
   - edge-aware loss for hair, hands, feet, silhouettes
3. Temporal distillation
   - optical-flow warp teacher labels
   - occlusion and motion-boundary masks
   - penalize flicker only where correspondence is valid
4. Domain mix
   - dance held-out clips
   - general movie/street clips
   - synthetic/stereo scenes
5. Deployment
   - export ncnn FP16
   - benchmark 320/384/512
   - install side-by-side APK
   - only then notify main developer to replace default

## Resource policy
- Use Colab only for teacher inference and student training
- Cache all source archives and hashes in Drive
- Stop runtimes after each experiment
- Keep original and Edge01 untouched until release gate passes
