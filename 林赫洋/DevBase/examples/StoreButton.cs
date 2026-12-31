using UnityEngine;

public sealed class StoreButton : MonoBehaviour
{
    public int target;
    public void OnClick() => DoorEvents.Open(target);
}
