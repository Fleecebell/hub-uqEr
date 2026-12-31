using System;
using System.Collections.Generic;

public interface IBagView
{
    event Action<int> Clicked;
    void Draw(int index, InventoryModel.Slot slot);
}

public sealed class InventoryController
{
    readonly InventoryModel bag;
    readonly IBagView view;
    int selected = -1;
    bool active;
    public InventoryController(InventoryModel model, IBagView panel)
    {
        bag = model;
        view = panel;
    }

    public void Open()
    {
        if (active) return;
        active = true;
        view.Clicked += Click;
        bag.Changed += Refresh;
        for (int i = 0; i < bag.Size; i++) Refresh(i);
    }
    void Refresh(int i) => view.Draw(i, bag[i]);
    void Click(int i)
    {
        if ((uint)i >= bag.Size) return;
        if (selected < 0)
        {
            if (bag[i].count > 0) selected = i;
            return;
        }
        int from = selected;
        selected = -1;
        bag.Move(from, i, bag[from].count);
    }
    public void Close()
    {
        active = false;
        selected = -1;
        view.Clicked -= Click;
        bag.Changed -= Refresh;
    }
}
