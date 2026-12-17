using UnityEngine;

// Produces joint-space goals for the arm. With emitActions on, it also sends the goal
// straight to the actuators (used for rollout collection: random goals held for holdSeconds).
// With emitActions off, something else (WorldModelController) turns the goal into actions.
[DefaultExecutionOrder(-10)]
public class ArmJointController : MonoBehaviour
{
    public ArmAgent agent;
    public float holdSeconds = 1.5f;

    // Sampling/clipping range per joint (radians). Defaults keep the upper arm above
    // horizontal (shoulder_lift in [-pi, 0]); other joints use [-pi, pi].
    public Vector2[] jointRanges =
    {
        new(-Mathf.PI, Mathf.PI),
        new(-Mathf.PI, 0f),
        new(-Mathf.PI, Mathf.PI),
        new(-Mathf.PI, Mathf.PI),
        new(-Mathf.PI, Mathf.PI),
        new(-Mathf.PI, Mathf.PI),
    };

    // The "home" keyframe from ur5e.xml: arm upright, elbow bent.
    public float[] homeTargets = { -1.5708f, -1.5708f, 1.5708f, -1.5708f, -1.5708f, 0f };

    [Range(0f, 1f)]
    public float randomScale = 0.35f;

    public bool emitActions = true;

    // Random seed for goal sampling; change it to get a different rollout.
    public int seed = 0;

    float[] target;
    float hold;
    bool ready;
    bool externalGoal;
    System.Random rng;

    public float[] CurrentTarget => target;

    void Start()
    {
        if (agent == null)
            agent = GetComponent<ArmAgent>();
        if (agent == null)
        {
            Debug.LogError("ArmJointController needs an ArmAgent.");
            enabled = false;
            return;
        }
        rng = new System.Random(seed);
    }

    void FixedUpdate()
    {
        if (!agent.Ready)
            return;

        if (!ready)
        {
            if (homeTargets == null || homeTargets.Length != agent.ActionSize ||
                jointRanges == null || jointRanges.Length != agent.ActionSize)
            {
                Debug.LogError("ArmJointController: homeTargets and jointRanges need " +
                               agent.ActionSize + " entries.");
                enabled = false;
                return;
            }
            target = new float[agent.ActionSize];
            PlaceTarget(true);
            ready = true;
        }

        // Count whole physics steps: summing a float dt (0.01999999) drifts and gave 151-step holds.
        // Random goals only while nobody else (IkGoalProvider) is providing them.
        hold += 1f;
        if (!externalGoal && hold >= Mathf.Max(1, Mathf.RoundToInt(holdSeconds / Time.fixedDeltaTime)))
        {
            PlaceTarget(false);
            hold = 0f;
        }

        if (emitActions)
        {
            agent.SetAction(target);
            agent.ApplyAction();
        }
    }

    // Goal from another script (IkGoalProvider). Stops the random goal sampling.
    public void SetGoal(float[] goal)
    {
        if (target == null || goal == null)
            return;
        for (int i = 0; i < target.Length && i < goal.Length; i++)
            target[i] = Mathf.Clamp(goal[i], jointRanges[i].x, jointRanges[i].y);
        externalGoal = true;
    }

    public void ActionFrom(float[] destination)
    {
        if (target == null)
            return;
        System.Array.Copy(target, destination, Mathf.Min(target.Length, destination.Length));
    }

    // home=true: go to homeTargets. Otherwise sample uniformly in
    // home +/- (hi - lo)/2 * randomScale, clipped to jointRanges
    // (same rule as sample_goal in train_controller.py).
    public void PlaceTarget(bool home)
    {
        if (target == null)
            return;
        for (int i = 0; i < target.Length; i++)
        {
            float lo = jointRanges[i].x;
            float hi = jointRanges[i].y;
            float value = homeTargets[i];
            if (!home)
            {
                float span = (hi - lo) * 0.5f * randomScale;
                value += (float)(rng.NextDouble() * 2.0 - 1.0) * span;
            }
            target[i] = Mathf.Clamp(value, lo, hi);
        }
        hold = 0f;
    }
}
