# Step 5 Reflection

**1. What were the hardest part for you, and what part was the easiest? How did you overcome this difficulty?**

One of the hardest parts for me was the C# code. I'm not really familiar with C#, so the C# scripts were written by AI, and when something didn't work I didn't know where to start. I read the comments in the code and asked the AI to explain the parts I didn't get, then tested one thing at a time and checked the Console. The arm following the ball was also hard because when the ball was behind it, the arm turned the wrong way and got stuck. Collecting the data was the easiest part. I added the recording script, pressed Play and waited about 6 minutes.

**2. How does your World Model work? What data is collected, what is your model architecture, what does your model predict?**

I let the arm move to random poses and saved around 70,000 steps. Each step has the joint angles and speeds and the command that was sent. It also saves what the arm looked like one step later. The model is a small neural network that guesses the next step from the current one. One step was fine but when it kept going on its own guesses it got worse.

**3. How does your controller work? How is it trained, how does it connect to your world model, what does it control?**

The controller is a simple rule. It looks at how far each joint is from the goal and how fast it's moving, and decides where the joint should go next. I trained it with CMA-ES, which tries a lot of random settings and keeps the better ones. The training ran inside the world model and not the real simulation so it only took under a minute. In Unity it controls the 6 joints and the arm got to most of the targets.

**4. What does your IK solver do? How does it work and how does it connect to your controller? Why and how did you pick this algorithm?**

The IK finds joint angles that put the end of the arm on the ball. I used damped least squares, which changes the angles a little at a time until the arm is close. Those angles go to the controller as the goal and the controller moves the arm there. I picked it because it was simple enough for me to follow and the damping keeps the arm from shaking when it's stretched out.

**5. How has your understanding of World Models changed while doing this assignment?**

Before this I thought a world model had to be really accurate to be useful. Mine wasn't that accurate, but the controller trained in it still worked on the real arm, which I didn't expect. I also didn't think the mistakes would add up that much over time. You can see it when the ghost arm slowly drifts away from the real one.

**6. How might you implement what you have learned here into your Term Project?**

In our term project a character climbs on boxes that can move and fall. Maybe we could record what happens while it climbs and train a small model to guess what the boxes will do next. Then the character could check if a box is safe before stepping on it. I'd only trust it for short guesses though, the mistakes added up pretty fast in this assignment.
