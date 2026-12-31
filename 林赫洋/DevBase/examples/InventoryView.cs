using System;
using UnityEngine;
using UnityEngine.UI;
using TMPro;

public sealed class InventoryView : MonoBehaviour, IBagView
{
    [SerializeField] Button[] cells;
    [SerializeField] TMP_Text[] labels;
    InventoryController controller;
    public event Action<int> Clicked;

    void Awake()
    {
        for (int i = 0; i < cells.Length; i++)
        {
            int slot = i; // 每次循环单独保存索引
            cells[i].onClick.AddListener(() => Clicked?.Invoke(slot));
        }
    }
    public void Bind(InventoryModel bag)
    {
        if (cells.Length != bag.Size || labels.Length != bag.Size)
            throw new InvalidOperationException("格子数与背包容量不一致");
        controller?.Close();
        controller = new InventoryController(bag, this);
        if (isActiveAndEnabled) controller.Open();
    }
    void OnEnable() => controller?.Open();
    void OnDisable() => controller?.Close();

    public void Draw(int i, InventoryModel.Slot s)
    {
        labels[i].text = s.count == 0 ? "空" : $"物品 {s.id} × {s.count}";
    }
}
