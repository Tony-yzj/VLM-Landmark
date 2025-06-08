#version 330 core
out vec4 FragColor;

in vec2 TexCoords;
in vec3 Normal;

uniform sampler2D texture_diffuse1;
uniform vec3 SHCoeffs[9];

// Spherical Harmonic Base
float shBasis0(vec3 n) { return 0.282095; }
float shBasis1(vec3 n) { return -0.488603 * n.y; }
float shBasis2(vec3 n) { return 0.488603 * n.z; }
float shBasis3(vec3 n) { return -0.488603 * n.x; }
float shBasis4(vec3 n) { return 1.092548 * n.x * n.y; }
float shBasis5(vec3 n) { return -1.092548 * n.y * n.z; }
float shBasis6(vec3 n) { return 0.315392 * (3.0 * n.z * n.z - 1.0); }
float shBasis7(vec3 n) { return -1.092548 * n.x * n.z; }
float shBasis8(vec3 n) { return 0.546274 * (n.x * n.x - n.y * n.y); }

vec3 computeSHIrradiance(vec3 normal)
{
    vec3 n = normalize(normal);
    vec3 irradiance = vec3(0.0);
    // Spherical Harmonics coefficients for the irradiance environment map
    irradiance += SHCoeffs[0] * shBasis0(n) * 0.886227;  // l=0权重
    irradiance += SHCoeffs[1] * shBasis1(n) * 2.0;
    irradiance += SHCoeffs[2] * shBasis2(n) * 2.0; 
    irradiance += SHCoeffs[3] * shBasis3(n) * 2.0;
    irradiance += SHCoeffs[4] * shBasis4(n) * 0.5;
    irradiance += SHCoeffs[5] * shBasis5(n) * 1.0;
    irradiance += SHCoeffs[6] * shBasis6(n) * 0.75;
    irradiance += SHCoeffs[7] * shBasis7(n) * 1.0;
    irradiance += SHCoeffs[8] * shBasis8(n) * 0.5;
    
    return max(irradiance, vec3(0.0)); 
}

void main()
{    
    vec3 ambient = computeSHIrradiance(Normal);
    vec4 texColor = texture(texture_diffuse1, TexCoords);
    vec3 finalColor = ambient * texColor.rgb;
    // FragColor = vec4(finalColor, texColor.a);
    // FragColor = vec4(ambient, 1.0); // Uncomment to visualize the ambient light only
    FragColor = texColor; // Uncomment to disable sphere harmonic lighting
}