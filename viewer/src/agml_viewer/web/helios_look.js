// Helios's own look in the browser: the lighting of Helios's visualizer shader
// (sim/helios-src/helios-core/plugins/visualizer/shaders/primaryShader.frag, lightingModel 1 "phong", without shadows),
// ported to three.js, with Helios's defaults (VisualizerRendering.cpp, Visualizer.h):
//   vertex colours brightened by colorBoost 1.5 in display space, then decoded to linear light;
//   ambient = 1.0 * mix(ground (0.35, 0.30, 0.22), sky (0.50, 0.60, 0.75), 0.5 * n_up + 0.5) * albedo, with the normal
//     turned to face the camera (the back of a leaf picks up ambient light);
//   diffuse = 0.8 * max(0, N.L) * albedo, with the true normal (a leaf turned from the light gets none);
//   GGX specular, roughness 0.25, refractive index 1.5, white;
//   colour = (1, 0.9, 0.8) * (ambient + diffuse + specular), then ACES tone mapping (pre-exposure 0.6) and sRGB.
// Exact colours (Helios's enableExactColorMode): no colorBoost and no linear pipeline, so the stored colours are lit
// as they are, in display space, with no tone mapping or sRGB encoding; the same light and shading otherwise.
// The light comes from the direction the library's renders use (sim/library/build.py render: (0.6, -0.4, 0.7) in
// Helios's z-up frame, (0.6, 0.7, 0.4) in the viewer's y-up one).
import * as THREE from "three";

export const LIGHT = new THREE.Vector3(0.6, 0.7, 0.4).normalize();

const PARS = /* glsl */ `
varying vec3 vHeliosWorld;
uniform vec3 heliosLight;
vec3 hSrgbToLinear(vec3 c){ return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, vec3(lessThanEqual(c, vec3(0.04045)))); }
vec3 hLinearToSrgb(vec3 c){ c = max(c, vec3(0.0)); return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92, vec3(lessThanEqual(c, vec3(0.0031308)))); }
vec3 hAces(vec3 x){ x *= 0.6; return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
float hFresnel(float c, float n){
  c = clamp(c, 0.0, 1.0);
  float g = sqrt(max(n * n - 1.0 + c * c, 0.0));
  float a = (g - c) / (g + c);
  float b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
  return 0.5 * a * a * (1.0 + b * b);
}
float hGgx(vec3 N, vec3 L, vec3 V, float alpha, float n){
  float NdotL = dot(N, L), NdotV = dot(N, V);
  if (NdotL <= 0.0 || NdotV <= 0.0) return 0.0;
  vec3 H = normalize(L + V);
  float NdotH = max(dot(N, H), 0.0), VdotH = max(dot(V, H), 0.0);
  float a2 = alpha * alpha;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  float vis = 0.5 / (NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2) + NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2));
  return a2 / (d * d) * vis * hFresnel(VdotH, n) * NdotL;
}
`;

const LIGHTING = /* glsl */ `
  vec3 hV = normalize(cameraPosition - vHeliosWorld);
  vec3 hFacing = normalize(cross(dFdx(vHeliosWorld), dFdy(vHeliosWorld)));
  if (dot(hFacing, hV) < 0.0) hFacing = -hFacing;               // towards the camera
  vec3 hN = gl_FrontFacing ? hFacing : -hFacing;                 // the surface's own side: its winding
  vec3 hAlbedo = diffuseColor.rgb;
  vec3 hAmbient = mix(vec3(0.35, 0.3, 0.22), vec3(0.5, 0.6, 0.75), 0.5 * hFacing.y + 0.5) * hAlbedo;
  float hNdotL = max(0.0, dot(hN, heliosLight));
  vec3 hDiffuse = 0.8 * hNdotL * hAlbedo;
  vec3 hSpecular = vec3(hNdotL > 0.0 ? hGgx(hN, heliosLight, hV, 0.25, 1.5) : 0.0);
  vec3 hColour = vec3(1.0, 0.9, 0.8) * (hAmbient + hDiffuse + hSpecular);
  #ifdef HELIOS_EXACT
    gl_FragColor = vec4(clamp(hColour, 0.0, 1.0), diffuseColor.a);
  #else
    gl_FragColor = vec4(hLinearToSrgb(hAces(hColour)), diffuseColor.a);
  #endif
`;

// A material that draws like Helios: the source material's vertex colours, texture and outline (alpha test), lit as
// above. Works for plain and instanced meshes. The output is already display colour, so three adds no tone mapping or
// colour conversion of its own.
export function heliosMaterial(source, { exact = false } = {}) {
  const m = new THREE.MeshBasicMaterial({
    color: source.color ?? new THREE.Color(1, 1, 1), map: source.map ?? null, vertexColors: !!source.vertexColors,
    alphaTest: source.alphaTest ?? 0, side: THREE.DoubleSide, transparent: false,
  });
  m.toneMapped = false;
  if (exact) m.defines = { HELIOS_EXACT: "" };
  m.onBeforeCompile = (s) => {
    s.uniforms.heliosLight = { value: LIGHT };
    s.vertexShader = "varying vec3 vHeliosWorld;\n" + s.vertexShader.replace("#include <project_vertex>", `#include <project_vertex>
      vec4 hW = vec4(transformed, 1.0);
      #ifdef USE_INSTANCING
        hW = instanceMatrix * hW;
      #endif
      vHeliosWorld = (modelMatrix * hW).xyz;`);
    s.fragmentShader = PARS + s.fragmentShader
      // colorBoost: Helios brightens vertex colours by 1.5 in display space before decoding them
      .replace("#include <color_fragment>", `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
        #ifdef HELIOS_EXACT
          diffuseColor.rgb *= vColor.rgb;
        #else
          diffuseColor.rgb *= hSrgbToLinear(clamp(hLinearToSrgb(vColor.rgb) * 1.5, 0.0, 1.0));
        #endif
      #endif
      #ifdef HELIOS_EXACT
        diffuseColor.rgb = hLinearToSrgb(diffuseColor.rgb);   // display values, as the Context stores them
      #endif`)
      .replace("#include <opaque_fragment>", LIGHTING)
      .replace("#include <tonemapping_fragment>", "")
      .replace("#include <colorspace_fragment>", "");
  };
  m.customProgramCacheKey = () => (exact ? "helios-exact" : "helios-look");
  return m;
}
