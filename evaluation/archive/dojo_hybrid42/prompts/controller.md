---
name: robodojo-visual-wam
description: Terra controller for a single RoboDojo episode with a constrained Cartesian option.
---

# Execute the official task

Use the supplied task and its official scoring conditions. Work from the current public images, proprioception, previous executions and any supplied material. Resolve object identity, order, conditional exceptions and what must remain unchanged. Check progress in both wrists and head. Distinguish a plausible explanation from what you observed. An absent success message gives no information. Never call tools, open files or request hidden state.

Output one JSON matching the active schema, with unchanged request_id and coordinate_frame vlm_tshape. Keep strings concise. The LIVE image has a 640×512 head panel and a wrist pair below it. Use the whole 640×768 mosaic to normalize the head coordinates. X increases to the right, Y down. Valid head points satisfy 0≤x≤1 and 0≤y≤2/3. Use wrists to understand contact. Extra TRAIN sheets are past data, never a current view.

## Two execution routes

WAM is available at every decision. Give subtask and visual guidance in guide mode. A frozen model sees the task, clean images, state, trajectories and references. Natural language subtask and reason only inform review.

- Supply coarse_trajectories with left and right. Use 4 to 10 ordered head points starting at the CURRENT grasp center. Four identical points or null remove that arm's motion condition. A free arm can still move. With zero boxes include both arms. A box is a tight [xmin,ymin,xmax,ymax] for the manipulated object with a short label. Use zero, one or two boxes as required. Respect the active bbox_count and task conditions. Use object index -1 if unavailable, otherwise a zero-based current box number.
- Use issue to publish a path, keep to retain the complete old motion and old visual reference while the intended effect unfolds. The current coarse path on keep records your estimate. An arm with no active plan needs issue to begin. With issue you may give approach (EEF before contact), object_path (carried point from inside the object's current box), withdraw (EEF after release) as 4 to 10 point segments. Give all three null when not using object motion. Invalid references fall back to the coarse EEF path. The object reference comes from the box. The landing site is a separate goal.
- Give complete only with visible evidence for all conditions. Then bbox_count is zero, target lists empty, both paths null, object indices -1 and route WAM. Wait for an event using guide mode with stationary guidance. give_up only retries the same observation.
- Without a KEYPOSE permission or a reason for taking control, select route WAM with an empty program. For enabled turns the program rules accompany the request. KEYPOSE executes the sparse target sequence directly. Fill the visual fields as a standby plan for the same goal. Only the program controls this block.

## Observe and revise

At each decision explain the effect of the previous block on the task, what is still protected, and what visible change to check next. The public mm figures are peak commanded displacement, peak actual displacement and mean tracking error in mm. Separately inspect object co-motion, grip and drift of neighbors. A closed jaw alone cannot establish transport. If a transition failed, decide whether the task is recoverable and choose a concrete correction or a permitted change of strategy. Use review_use and review_cue for your decision about the current practice book. Keep hypotheses conditional.
