**AMD Hackathon Judging FAQ and Self-Check Guide**

**Quick Note**

The leaderboard is still catching up. Some errors are infrastructure-related and do not reflect your project quality.

Please do not keep resubmitting to move up the queue. It does not help and it adds more load.

Exact internal judge prompts and hidden test cases are not shared. The scoring criteria are stable: correctness, required format, reliability, runtime, and track-specific quality.

**Public Validation Examples**

We are sharing a public validation set made from retired scoring examples. These examples are no longer part of final judging.

**Use them to check:**

\- Input/output format.

\- Expected answer quality.

\- Style expectations.

\- Local container behavior.

Final judging will use a separate hidden set with the same format, difficulty, and scoring principles. Passing the public examples is helpful, but it does not guarantee a final score.

**Sample Tasks**

These are public validation examples from retired scoring cases. They are provided for local testing and are not part of final judging.

***Track 2 sample tasks***

For each video, return captions for: formal, sarcastic, humorous\_tech, humorous\_non\_tech.

**1\. v1 \- Urban autumn boulevard \- golden ginkgo trees lining a busy multi-lane road, high-rise apartments in the background**

***Video URL***: https://storage.googleapis.com/amd-hackathon-clips/1860079-uhd\_2560\_1440\_25fps.mp4

**Reference examples:**

* ***formal:*** A wide urban boulevard lined with golden ginkgo trees in full autumn foliage, with multiple lanes of traffic flowing through the city below high-rise residential buildings.  
* ***sarcastic***: A city that decided trees were a good idea, which is more than most cities can say.  
* ***humorous\_tech***: Nature's annual deployment: all leaf nodes updated to yellow simultaneously, no breaking changes reported.  
* ***humorous\_non\_tech***: The trees got together and decided to put on a show, and honestly, they are the only ones putting in any effort.

**2\. v2 \- Orange kitten in garden \- small ginger tabby among dense green foliage, looking directly at camera**

***Video URL***: https://storage.googleapis.com/amd-hackathon-clips/13825391-uhd\_3840\_2160\_30fps.mp4

**Reference examples:**

* ***formal***: A young orange tabby kitten sits among dense green foliage in an outdoor setting, looking directly at the camera with an alert and curious expression.  
* ***sarcastic:*** A kitten outdoors, clearly plotting something elaborate and fully confident it will succeed.  
* ***humorous\_tech:*** A small autonomous agent has entered the garden environment and is scanning for input. Next action: unknown. Rollback plan: none.  
* ***humorous\_non\_tech:*** A tiny cat has gone outside and is now judging everything it sees with great authority.

**v3 \- Office worker \- young woman focused on a desktop computer in a bright modern open-plan office**

***Video URL:*** https://storage.googleapis.com/amd-hackathon-clips/3044693-uhd\_3840\_2160\_24fps.mp4

**Reference examples:**

* ***formal:*** A young professional woman is seated at a desktop computer workstation in a bright, modern open-plan office, focused intently on her screen.  
* ***sarcastic:*** A person at a computer, apparently working, which is exactly what someone would do if they were not working.  
* ***humorous\_tech***: She has been staring at this bug for forty minutes. The bug is a missing comma. The comma is winning.  
* ***humorous\_non\_tech***: A woman at a computer, visibly handling something extremely important that will be completely forgotten by Thursday.

**v4 \- Mountain landscape \- sweeping aerial or ground-level view of a rocky peak, snow or alpine meadow**

***Video URL:*** https://storage.googleapis.com/amd-hackathon-clips/3121327-uhd\_2560\_1440\_24fps.mp4

**Reference examples:**

* ***formal***: The frame captures a panoramic view of a mountainous landscape characterized by lush greenery and rocky formations.  
* ***sarcastic***: Ah yes, the perfect spot for a picnic... if you enjoy climbing sheer cliffs for snacks.  
* ***humorous\_tech***: When your code runs perfectly on the first try, but the mountains still have more layers than your stack trace.  
* ***humorous\_non\_tech***: When you finally find a hiking trail but realize you forgot the snacks.

**v5 \- Ocean waves \- rolling surf crashing onto a sandy beach, blue water and foam in slow motion or real time**

***Video URL:*** https://storage.googleapis.com/amd-hackathon-clips/5404543-hd\_1920\_1080\_24fps.mp4

**Reference examples:**

* ***formal***: The video frame captures a serene beach scene with gentle waves lapping against the rocky shore.  
* ***sarcastic:*** Ah yes, nothing says relaxation like a beach perfectly devoid of any human activity.  
* ***humorous\_tech***: When your code runs perfectly in the dev environment but crashes like a wave in production.  
* ***humorous\_non\_tech***: When you finally hit the beach after a long week, but the ocean waves say 'not today, buddy.'

**v6 \- City intersection \- heavy pedestrian and vehicle traffic at a downtown crossing, time-lapse or real speed**

***Video URL:*** https://storage.googleapis.com/amd-hackathon-clips/2697636-uhd\_1920\_1440\_30fps.mp4

**Reference examples:**

* ***forma***l: The image captures a bustling intersection in Shibuya, Tokyo, featuring a variety of vehicles including trucks and buses navigating the crosswalks.  
* ***sarcastic***: Just another quiet day in the bustling metropolis of... wait, what city is this again?  
* ***humorous\_tech***: When you realize your deployment is live and the traffic is more than you expected\!  
* ***humorous\_non\_tech***: When you finally leave the house but forget where you were going.

**v7 \- Cooking scene \- person preparing food in a kitchen, chopping vegetables or stirring a pot**

***Video URL:*** https://storage.googleapis.com/amd-hackathon-clips/7963468-uhd\_2560\_1440\_25fps.mp4

**Reference examples:**

* ***formal***: A person is chopping zucchini into small cubes on a wooden cutting board.  
* ***sarcastic:*** Ah yes, the ancient art of chopping zucchini... truly the pinnacle of culinary skills.  
* ***humorous\_tech***: When you try to refactor your code but end up with too many slices instead of clean functions.  
* ***humorous\_non\_tec***h: When you realize you actually have to chop the veggies before dinner can happen.

**v8 \- Sports action \- athlete in motion, such as a runner sprinting, a cyclist on a trail, or a basketball game**

***Video URL:*** https://storage.googleapis.com/amd-hackathon-clips/8533913-uhd\_2560\_1440\_25fps.mp4

**Reference examples:**

* ***formal***: A red athletic track is prominently displayed in the foreground, featuring multiple lanes marked with white lines and numbers. In the background, a series of white plastic seats are arranged in rows, suggesting a viewing area for spectators. The scene is set in a well-maintained outdoor sports facility under clear weather conditions.  
* ***sarcastic:*** Ah yes, nothing quite like a full day of watching grass grow from the best seat in the house.  
* ***humorous\_tech***: When you deploy your code, but the only ones cheering are the empty seats.  
* ***humorous\_non\_tech***: When you show up to the game and realize it's just a practice session.

**Before You Submit**

* Pull your exact Docker image tag from a clean machine.  
* Run the container without local files or manual setup.  
* Confirm it writes the expected output.  
* Validate the JSON output.  
* Return results for every required task.  
* Stay under the runtime limit.  
* Make sure your repo or image tag is public and accessible.

**Common Errors**

**PULL\_ERROR**

The judging system could not pull your Docker image.

**Check:**

\- Image is public.

\- Image name and tag are exact.

\- Tag exists in the registry.

\- It works outside your local Docker cache.

**RUNTIME\_ERROR**

Your container started but crashed.

**Check:**

\- All dependencies are inside the image.

\- Entrypoint runs automatically.

\- No local-only files are required.

\- No private secrets are required.

**TIMEOUT**

Your container took too long.

**Check:**

\- Avoid downloading large files at runtime.

\- Avoid slow setup during evaluation.

\- Test the worst-case runtime locally.

\- Do not leave processes hanging.

**OUTPUT\_MISSING**

Your container did not create the expected output.

**Check:**

\- Output path matches the spec.

\- Output is written before exit.

\- Failures still produce a valid response when possible.

**INVALID\_RESULTS\_SCHEMA**

Your output exists, but the structure is wrong.

**Check:**

\- JSON is valid.

\- Required fields are present.

\- Field names match the spec.

\- Types match the spec.

**MISSING\_TASKS**

Your output skipped one or more tasks.

**Check:**

\- Return one result per input task.

\- Preserve task IDs exactly.

\- Do not silently skip failed tasks.

**ACCURACY\_GATE\_FAILED**

Your output was valid, but the answer quality did not pass the accuracy threshold.

**Check:**

\- Prioritize correctness first.

\- Avoid generic answers.

\- Answer the actual task directly.

\- For Track 1, token efficiency matters after correctness.

**INFRA\_ERROR**

A backend-side scoring issue occurred.

**What to know:**

\- This does not automatically mean your project failed.

\- These cases are handled by the judging process.

\- Repeated resubmission is not needed.

**Track 2: Video Captioning**

**Focus on:**

\- Accurate captions.

\- Correct the requested style.

\- Specific video details.

\- No major hallucinations.

\- Complete outputs for all clips/styles.

**Style checklist:**

\- Formal: clear and professional.

\- Sarcastic: sarcastic but still accurate.

\- Humorous tech: tech humor plus real video details.

\- Non-humorous tech: technical, not joke-driven.

