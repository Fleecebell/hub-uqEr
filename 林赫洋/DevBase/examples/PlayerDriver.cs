using UnityEngine;

public sealed class PlayerDriver : MonoBehaviour
{
    readonly Machine fsm = new Machine();
    Vector2 input;
    void Awake()
    {
        fsm.Add(Mode.Idle, new IdleState(fsm));
        fsm.Add(Mode.Move, new MoveState(fsm, Move));
        fsm.Add(Mode.Attack, new AttackState(fsm));
        fsm.Add(Mode.Dead, new DeadState(fsm));
        fsm.Change(Mode.Idle);
    }
    void Update()
    {
        input = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
        fsm.Moving = input.sqrMagnitude > 0.01f;
        fsm.AttackPressed = Input.GetKeyDown(KeyCode.Space);
        fsm.Killed = Input.GetKeyDown(KeyCode.K);
        fsm.Tick(Time.deltaTime);
    }
    void Move(float dt)
    {
        transform.position += (Vector3)input.normalized * (4f * dt);
    }
}
