using System;
using UnityEngine;

public static class DoorEvents
{
    public static event Action<int> Requested;
    public static void Open(int id) => Requested?.Invoke(id);
}

public sealed class Door : MonoBehaviour
{
    public int id;
    public GameObject panel; // 子物体，控制碰撞与显示
    void OnEnable() => DoorEvents.Requested += OnOpen;
    void OnDisable() => DoorEvents.Requested -= OnOpen;
    void OnOpen(int target)
    {
        if (id == target) panel.SetActive(false);
    }
}
