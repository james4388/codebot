---
name: complete-herbalife-training
description: >-
  Efficiently navigate to and solve the Herbalife training without getting stuck or hitting reasoning limits .
---

## Steps

### 1. Login to Herbalife university
- Use the `browser_goto` tool to navigate directly to the problems list: `https://herbalife.csod.com/`
- Dues to SSO login we cannot login using browser tool. Use ask_user tool to ask user to login.

### 2. Navigate to Training Page
- If user already give the training link, go directly to that link.
- Otherwise, find the title of the training user ask you to complete in search box
- Click Launch button to start the training.
- Training usually have 3 modes, video, audio and silent. Since agent cannot watch video the best mode to complete is silent (only image and text) 

### 3. Complete the Training
Use your visual tool to see what is requested on the slide and follow that. Usually they require you to click some element to reveal the content to move on. Sometimes it could ask you to finish a small quiz.
The main Next button will be disabled until you finish all requested content.
DO NOT ESTIMATE coordination from your visual. try to utilize data-agent-id to click the element.
Training usually have these types:
- Slides of images: you will need to click > button to move on to last slide
- Quiz, have to read question and select correct answer.
- Cards or list of items, you will need to click each card/item to reveal the content. Some card will bahe Return button to return to the main list.
- When ever you see Return button, click it


## Tips
- **Use Subagents for Trial and Error**: To avoid overflowing your context window when navigating complex interactive slides (like quizzes or multi-step cards), spawn a subagent to perform the trial-and-error steps. Ask the subagent to figure out the solution and return a concise summary of exactly what elements to interact with. This keeps your main context clean and focused.
