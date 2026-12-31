using System;
using System.Collections.Generic;

public enum Mode { Idle, Move, Attack, Dead }

public abstract class StateBase
{
    protected readonly Machine owner;
    protected StateBase(Machine m) { owner = m; }
    public virtual void Enter() {}
    public abstract void Tick(float dt);
    public virtual void Exit() {}
}
public sealed class Machine
{
    readonly Dictionary<Mode,StateBase> states = new Dictionary<Mode,StateBase>();
    public Mode? Current { get; private set; }
    public bool Moving, AttackPressed, Killed;
    public void Add(Mode id, StateBase state) => states.Add(id, state);
    public void Change(Mode id)
    {
        if (Current == id || Current == Mode.Dead) return;
        if (!states.TryGetValue(id, out var next))
            throw new InvalidOperationException("未注册状态 " + id);
        if (Current.HasValue) states[Current.Value].Exit();
        Current = id;
        next.Enter();
    }
    public void Tick(float dt)
    {
        if (Killed) Change(Mode.Dead);
        else if (AttackPressed) Change(Mode.Attack);
        if (Current.HasValue) states[Current.Value].Tick(dt);
        AttackPressed = false;
    }
}
public sealed class IdleState : StateBase
{
    public IdleState(Machine m) : base(m) {}
    public override void Tick(float dt)
    {
        if (owner.Moving) owner.Change(Mode.Move);
    }
}
public sealed class MoveState : StateBase
{
    readonly Action<float> move;
    public MoveState(Machine m, Action<float> action) : base(m) { move = action; }
    public override void Tick(float dt)
    {
        if (!owner.Moving) { owner.Change(Mode.Idle); return; }
        move(dt);
    }
}
public sealed class AttackState : StateBase
{
    double left; // 用更高精度累计剩余秒数，减少重复减法的舍入误差
    public AttackState(Machine m) : base(m) {}
    public override void Enter() { left = 0.4; }
    public override void Tick(float dt)
    {
        left -= dt;
        if (left <= 0) owner.Change(owner.Moving ? Mode.Move : Mode.Idle);
    }
}
public sealed class DeadState : StateBase
{
    public DeadState(Machine m) : base(m) {}
    public override void Tick(float dt) {}
}
