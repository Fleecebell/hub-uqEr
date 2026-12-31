using System;
using System.Collections.Generic;

// 配置只存一份。格子只保存物品编号和数量。
public sealed class InventoryModel
{
    [Serializable]
    public struct Slot
    {
        public int id, count; // id = 0 约定为空
        public Slot(int id, int count) { this.id = id; this.count = count; }
    }
    readonly Dictionary<int, int> limits; // id → 堆叠上限
    readonly Slot[] slots;
    public event Action<int> Changed;
    public int Size => slots.Length;
    public Slot this[int i] => slots[i]; // 返回值副本
    public Slot[] Snapshot() => (Slot[])slots.Clone();

    public InventoryModel(int size, Dictionary<int,int> config)
    {
        slots = new Slot[size];
        limits = new Dictionary<int,int>(config);
    }

    // 返回剩余量，背包满时地面物品不能凭空消失
    public int TryAdd(int id, int amount)
    {
        if (amount < 0) throw new ArgumentOutOfRangeException();
        if (id <= 0 || !limits.TryGetValue(id, out int max) || max <= 0)
            return amount;
        for (int pass = 0; pass < 2; pass++)
        for (int i = 0; i < Size && amount > 0; i++)
        {
            Slot s = slots[i];
            if (s.id != (pass == 0 ? id : 0)) continue;
            int take = Math.Min(max - s.count, amount);
            if (take == 0) continue;
            slots[i] = new Slot(id, s.count + take);
            amount -= take;
            Changed?.Invoke(i); // 监听器只读取数据，避免重入修改
        }
        return amount;
    }

    public bool Move(int from, int to, int amount)
    {
        if ((uint)from >= Size || (uint)to >= Size || from == to) return false;
        Slot a = slots[from], b = slots[to];
        if (amount <= 0 || amount > a.count) return false;
        if (b.id == 0 || a.id == b.id)
        {
            int n = Math.Min(amount, limits[a.id] - b.count);
            if (n <= 0) return false;
            slots[to] = new Slot(a.id, b.count + n);
            slots[from] = a.count == n ? default : new Slot(a.id, a.count - n);
        }
        else
        {
            if (amount != a.count) return false;
            slots[from] = b;
            slots[to] = a;
        }
        Changed?.Invoke(from);
        Changed?.Invoke(to);
        return true;
    }

    public bool Remove(int i, int n)
    {
        if ((uint)i >= Size || n <= 0 || n > slots[i].count) return false;
        Slot s = slots[i];
        slots[i] = n == s.count ? default : new Slot(s.id, s.count - n);
        Changed?.Invoke(i);
        return true;
    }

    public bool Restore(Slot[] data)
    {
        if (data == null || data.Length != Size) return false;
        foreach (var s in data)
            if (s.id == 0 ? s.count != 0 :
                s.id < 0 || !limits.TryGetValue(s.id, out var max)
                || s.count < 1 || s.count > max) return false;
        Array.Copy(data, slots, Size);
        for (int i = 0; i < Size; i++) Changed?.Invoke(i);
        return true;
    }
}
