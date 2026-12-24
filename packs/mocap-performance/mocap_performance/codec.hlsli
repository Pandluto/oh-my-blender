float3 unpackP(uint3 a)
{
    uint3 q = uint3(
        a.x & 0x1FFFFFu,
        (a.x >> 21) | ((a.y & 0x3FFu) << 11),
        (a.y >> 10) & 0x1FFFFFu
    );
    return float3(q) * (4.0f / 2097151.0f) - 2.0f;
}

float3 unpackN(uint3 a)
{
    int ix = int(a.z << 16) >> 16;
    int iy = int(a.z) >> 16;
    float2 f = max(float2(ix, iy) * (1.0f / 32767.0f), -1.0f);
    float3 n = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));
    float t = (n.z < 0.0f) ? -n.z : 0.0f;
    n.xy += float2(n.x >= 0 ? -t : t, n.y >= 0 ? -t : t);
    return normalize(n);
}
