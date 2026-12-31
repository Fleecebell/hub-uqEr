using UnityEngine;
using System.Collections.Generic;
using System.IO;

public sealed class InventoryBootstrap : MonoBehaviour
{
    public InventoryView panel;
    public InventoryModel Bag { get; private set; }
    [System.Serializable] class SaveData { public InventoryModel.Slot[] slots; }
    string FileName => Path.Combine(Application.persistentDataPath, "demo-bag.json");
    void Awake()
    {
        Bag = new InventoryModel(6, new Dictionary<int,int> { [1] = 5, [2] = 1 });
        if (File.Exists(FileName))
        {
            try
            {
                var save = JsonUtility.FromJson<SaveData>(File.ReadAllText(FileName));
                if (!Bag.Restore(save?.slots)) Debug.LogWarning("存档与配置不符");
            }
            catch (System.Exception ex) { Debug.LogException(ex); }
        }
    }
    void Start() => panel.Bind(Bag);
    public void Save()
    {
        var data = new SaveData { slots = Bag.Snapshot() };
        File.WriteAllText(FileName, JsonUtility.ToJson(data));
    }
}
