using System;
using UnityEngine;


[DefaultExecutionOrder(-5)]
public class WorldModelController : MonoBehaviour
{
    public ArmAgent agent;
    public ArmJointController goals;
    public TextAsset controllerJson;

    // Weight of the new raw action in the blend (prev*(1-s) + raw*s). Must match
    // ACTION_SMOOTH / MAX_DELTA in train_controller.py, which the policy was trained with.
    [Range(0.0f, 1f)]
    public float actionSmoothing = 0.2f;

    public float maxDeltaPerStep = 0.05f;

    float[] W;
    float[] b;
    float[] jointLo;
    float[] jointHi;

    float[] features;
    float[] rawAction;
    float[] action;
    bool ready;
    bool hasAction;
    bool tookOverEmitActions;
    bool previousEmitActions;

    void Start()
    {
        if (agent == null)
            agent = GetComponent<ArmAgent>();
        if (goals == null)
            goals = GetComponent<ArmJointController>();
        if (agent == null || goals == null || controllerJson == null)
        {
            Debug.LogError("WorldModelController needs agent, goals, and controller.json.");
            enabled = false;
            return;
        }

        features = new float[agent.StateSize];
        rawAction = new float[agent.ActionSize];
        action = new float[agent.ActionSize];

        if (!Load(controllerJson.text))
        {
            enabled = false;
            return;
        }

        previousEmitActions = goals.emitActions;
        goals.emitActions = false;
        tookOverEmitActions = true;
        ready = true;
        Debug.Log(
            "WorldModelController ready (CMA-ES Controller C). " +
            "Goals come from ArmJointController; actions come from the learned linear policy.");
    }

    void OnEnable()
    {
        if (!ready || goals == null)
            return;

        previousEmitActions = goals.emitActions;
        goals.emitActions = false;
        tookOverEmitActions = true;
        hasAction = false;
    }

    void OnDisable()
    {
        if (tookOverEmitActions && goals != null)
        {
            goals.emitActions = previousEmitActions;
            tookOverEmitActions = false;
        }
        hasAction = false;
    }

    void FixedUpdate()
    {
        if (!ready || !agent.Ready || goals.CurrentTarget == null)
            return;

        // First step: continue from whatever the actuators are commanding now.
        if (!hasAction)
        {
            Array.Copy(agent.CurrentAction, action, agent.ActionSize);
            hasAction = true;
        }

        // Goal (random goal or IK solution, both via ArmJointController) -> raw policy action
        // -> smoothed/rate-limited action -> actuators.
        ActionFrom(agent.Observe(), rawAction);
        ApplySmoothing(rawAction, action);
        agent.SetAction(action);
        agent.ApplyAction();
    }

    // Raw (unsmoothed) policy action for a state, toward the current goal.
    public void ActionFrom(float[] state, float[] destination)
    {
        ActionFrom(state, goals.CurrentTarget, destination);
    }

    // Linear policy trained by train_controller.py: a = q + W [q - goal, qd] + b,
    // clipped to the joint range. W is ActionSize x StateSize, row-major.
    public void ActionFrom(float[] state, float[] goal, float[] destination)
    {
        int n = agent.ActionSize;
        for (int i = 0; i < n; i++)
        {
            features[i] = state[i] - goal[i];
            features[n + i] = state[n + i];
        }
        for (int r = 0; r < n; r++)
        {
            float sum = state[r] + b[r];
            int row = r * agent.StateSize;
            for (int c = 0; c < agent.StateSize; c++)
                sum += W[row + c] * features[c];
            destination[r] = Mathf.Clamp(sum, jointLo[r], jointHi[r]);
        }
    }

    // smoothed = clip(prev + clip((1-s) prev + s raw - prev, +-maxDelta), lo, hi),
    // where prev is the action applied on the previous step (smooth_action in train_controller.py).
    void ApplySmoothing(float[] raw, float[] smoothed)
    {
        SmoothStep(smoothed, raw, smoothed);
    }

    // Same smoothing for an arbitrary previous action (used by WorldModelDriver's forecast).
    public void SmoothStep(float[] prev, float[] raw, float[] destination)
    {
        for (int i = 0; i < agent.ActionSize; i++)
        {
            float blended = (1f - actionSmoothing) * prev[i] + actionSmoothing * raw[i];
            float delta = Mathf.Clamp(blended - prev[i], -maxDeltaPerStep, maxDeltaPerStep);
            destination[i] = Mathf.Clamp(prev[i] + delta, jointLo[i], jointHi[i]);
        }
    }

    bool Load(string json)
    {
        try
        {
            var data = JsonUtility.FromJson<ControllerFile>(json);
            if (data == null || data.W == null || data.b == null ||
                data.W.Length != agent.ActionSize * agent.StateSize ||
                data.b.Length != agent.ActionSize)
            {
                Debug.LogError(
                    "controller.json has unexpected W/b shapes for ActionSize=" +
                    agent.ActionSize + " StateSize=" + agent.StateSize + ".");
                return false;
            }

            W = data.W;
            b = data.b;
            jointLo = data.joint_lo != null && data.joint_lo.Length == agent.ActionSize
                ? data.joint_lo
                : CopyRangesLo();
            jointHi = data.joint_hi != null && data.joint_hi.Length == agent.ActionSize
                ? data.joint_hi
                : CopyRangesHi();
            return true;
        }
        catch (Exception exception)
        {
            Debug.LogException(exception);
            return false;
        }
    }

    float[] CopyRangesLo()
    {
        var result = new float[agent.ActionSize];
        for (int i = 0; i < agent.ActionSize; i++)
            result[i] = goals.jointRanges != null && i < goals.jointRanges.Length
                ? goals.jointRanges[i].x
                : -Mathf.PI;
        return result;
    }

    float[] CopyRangesHi()
    {
        var result = new float[agent.ActionSize];
        for (int i = 0; i < agent.ActionSize; i++)
            result[i] = goals.jointRanges != null && i < goals.jointRanges.Length
                ? goals.jointRanges[i].y
                : Mathf.PI;
        return result;
    }

    [Serializable]
    class ControllerFile
    {
        public string feature;
        public int state_size;
        public int action_size;
        public float[] W;
        public float[] b;
        public float[] joint_lo;
        public float[] joint_hi;
        public float[] home;
    }
}
