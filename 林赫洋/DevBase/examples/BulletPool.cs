using UnityEngine;
using UnityEngine.Pool;
public sealed class BulletPool : MonoBehaviour
{
    [SerializeField] Bullet prefab;
    ObjectPool<Bullet> pool;
    void Awake()
    {
        pool = new ObjectPool<Bullet>(
            () => Instantiate(prefab, transform),
            null,                           // 拿到后先配置再激活
            b => b.gameObject.SetActive(false),
            b => Destroy(b.gameObject),
            true, 8, 32);
        var warm = new Bullet[8];
        for (int i = 0; i < warm.Length; i++) warm[i] = pool.Get();
        foreach (var b in warm) pool.Release(b);
    }
    public void Fire()
    {
        Bullet b = pool.Get();
        b.Launch(this, transform.position, transform.right * 10f);
    }
    public void Return(Bullet bullet) => pool.Release(bullet);
    void OnDestroy() => pool?.Clear();
}
