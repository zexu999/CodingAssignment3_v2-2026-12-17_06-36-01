using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

// Logs (s_t, a_t, s_{t+1}) transitions to Assets/CA3/Data/rollout.csv.
// Row layout: StateSize + ActionSize + StateSize columns, no header
// (UR5e: 12 + 6 + 12 = 30), which is what train.py expects.
//
// Execution order -1: after ArmJointController (-10) has written this step's ctrl,
// and before MjScene (0) calls mj_step. So in each FixedUpdate the observed state is s_t
// and the agent's current action is the a_t that this mj_step will use.
[DefaultExecutionOrder(-1)]
public class RolloutRecorder : MonoBehaviour
{
    public ArmAgent agent;
    public ArmJointController controller;
    public int steps = 70000;

    // Runs the simulation faster than real time while recording (1 = real time).
    public float timeScale = 4f;
    public bool stopPlayWhenDone = true;
    public int logEvery = 5000;
    // If Play is stopped early, transitions collected so far are still saved when there are at least this many.
    public int minRowsToKeep = 1000;

    readonly List<float[]> states = new();
    readonly List<float[]> actions = new();
    readonly List<float[]> nextStates = new();

    int n;
    float[] prevS;
    float[] prevA;
    bool saved;
    float previousTimeScale = 1f;
    double errorSum;

    void Start()
    {
        if (agent == null)
            agent = GetComponent<ArmAgent>();
        if (controller == null)
            controller = GetComponent<ArmJointController>();
        if (agent == null || controller == null)
        {
            Debug.LogError("RolloutRecorder needs an ArmAgent and an ArmJointController.");
            enabled = false;
            return;
        }
        if (!controller.emitActions)
            Debug.LogWarning("RolloutRecorder: ArmJointController.emitActions is off; " +
                             "the arm will only move if another script sends actions.");

        states.Capacity = steps;
        actions.Capacity = steps;
        nextStates.Capacity = steps;
        // Keep stepping when the Unity window loses focus (e.g. while switching apps).
        Application.runInBackground = true;
        previousTimeScale = Time.timeScale;
        Time.timeScale = Mathf.Max(0.01f, timeScale);
        Debug.Log($"RolloutRecorder: collecting {steps} transitions at dt={Time.fixedDeltaTime}s " +
                  $"(~{steps * Time.fixedDeltaTime / Time.timeScale / 60f:F1} min wall time at timeScale {Time.timeScale}).");
    }

    void FixedUpdate()
    {
        if (saved || !agent.Ready)
            return;

        var s = (float[])agent.Observe().Clone();

        if (prevS != null)
        {
            states.Add(prevS);
            actions.Add(prevA);
            nextStates.Add(s);
            n++;
            errorSum += TrackingError();

            if (logEvery > 0 && n % logEvery == 0)
                Debug.Log($"RolloutRecorder: {n}/{steps}, mean joint tracking error {errorSum / n:F4} rad");
            if (n >= steps)
            {
                Save();
                return;
            }
        }

        // a_t is whatever was just applied for the coming mj_step.
        prevS = s;
        prevA = (float[])agent.CurrentAction.Clone();
    }

    // RMS over joints of (current q - commanded target), using the latest transition.
    float TrackingError()
    {
        if (n == 0)
            return 0f;
        var s = nextStates[n - 1];
        var a = actions[n - 1];
        float sum = 0f;
        for (int i = 0; i < agent.ActionSize; i++)
        {
            float e = s[i] - a[i];
            sum += e * e;
        }
        return Mathf.Sqrt(sum / agent.ActionSize);
    }

    void Save(bool partial = false)
    {
        if (saved || n == 0)
            return;
        saved = true;

        string dir = Path.Combine(Application.dataPath, "CA3", "Data");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "rollout.csv");

        var culture = CultureInfo.InvariantCulture;
        var sb = new StringBuilder(n * 30 * 12);
        for (int row = 0; row < n; row++)
        {
            AppendRow(sb, states[row], culture, false);
            AppendRow(sb, actions[row], culture, false);
            AppendRow(sb, nextStates[row], culture, true);
            sb.Append('\n');
        }
        File.WriteAllText(path, sb.ToString());

        int cols = states[0].Length + actions[0].Length + nextStates[0].Length;
        if (partial)
            Debug.LogWarning($"RolloutRecorder: stopped early, wrote the {n}/{steps} transitions collected so far ({cols} cols) to {path}");
        else
            Debug.Log($"RolloutRecorder: wrote {n} rows x {cols} cols to {path}");

        Time.timeScale = previousTimeScale;
#if UNITY_EDITOR
        UnityEditor.AssetDatabase.Refresh();
        if (stopPlayWhenDone && !partial)
            UnityEditor.EditorApplication.isPlaying = false;
#endif
    }

    static void AppendRow(StringBuilder sb, float[] values, CultureInfo culture, bool last)
    {
        for (int i = 0; i < values.Length; i++)
        {
            sb.Append(values[i].ToString("G9", culture));
            if (!last || i < values.Length - 1)
                sb.Append(',');
        }
    }

    void OnDisable()
    {
        Time.timeScale = previousTimeScale;
        // Leaving Play early (Stop button, Cmd+P) should not throw away what was collected.
        if (!saved && n >= minRowsToKeep)
            Save(partial: true);
        else if (!saved && n > 0)
            Debug.LogWarning($"RolloutRecorder stopped after only {n} transitions; nothing was written.");
    }
}
