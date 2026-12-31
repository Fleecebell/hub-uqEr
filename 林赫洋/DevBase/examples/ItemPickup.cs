using UnityEngine;

public sealed class ItemPickup : MonoBehaviour
{
    public InventoryBootstrap owner;
    public int itemId = 1, amount = 3;
    void OnTriggerEnter2D(Collider2D other)
    {
        if (amount <= 0 || !other.CompareTag("Player")) return;
        amount = owner.Bag.TryAdd(itemId, amount);
        if (amount == 0) Destroy(gameObject);
    }
}
