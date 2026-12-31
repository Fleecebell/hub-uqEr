using UnityEngine;

public sealed class Bullet : MonoBehaviour
{
    BulletPool owner;
    Vector3 velocity;
    float life;
    bool leased;
    public void Launch(BulletPool source, Vector3 start, Vector3 direction)
    {
        owner = source;
        velocity = direction;
        transform.position = start;
        life = 2f;
        leased = true;
        gameObject.SetActive(true);
    }
    void Update()
    {
        transform.position += velocity * Time.deltaTime;
        life -= Time.deltaTime;
        if (life <= 0) Finish();
    }
    void OnTriggerEnter2D(Collider2D other) => Finish();
    void Finish()
    {
        if (!leased) return;
        leased = false;
        velocity = Vector3.zero;
        var pool = owner;
        owner = null;
        if (pool) pool.Return(this);
        else Destroy(gameObject);
    }
}
