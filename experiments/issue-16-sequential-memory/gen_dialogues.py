#!/usr/bin/env python3
"""Issue #16 stage 1: compose multi-session training dialogues with exact labels.

Output records follow the LongMemEval oracle format (``question``, ``answer``,
``question_type``, ``question_date``, ``haystack_dates``, ``haystack_session_ids``,
``haystack_sessions`` as lists of ``{role, content}``, ``answer_session_ids``), plus a
``facts`` log. Several questions per history share one ``history_id`` so a trainer
can write the history once and answer each question.

Usage: gen_dialogues.py --out runs/issue-16/synth --train 6000 --val 500 --seed 0

The authored material (domains, fact schemas, phrasings, replies) is the first part of this file; it was
``dialogue_content.py`` until 2026-12-14 and was moved here unchanged. Checked: the merged file writes
byte-identical ``train.jsonl`` and ``val.jsonl`` to the former pair for the stage-1 arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timedelta
from pathlib import Path


# ===================================================================== authored material
# Authored material for the stage-1 dialogue generator (issue #16).
#
# Written by Claude (2026-12-04) to resemble LongMemEval's chats: a user mentions
# personal facts in passing while asking for help; the assistant answers with a
# few paragraphs of advice, sometimes naming a specific recommendation. The
# generator (``gen_dialogues.py``) composes histories from this material and
# derives exact labels, so every fact here is a slot the generator fills.
#
# Slot syntax in phrasings: ``{v}`` the value, ``{d}`` a date phrase, ``{n}`` a count.
# Each domain has:
#   attrs    – stable facts the user states once (single-session-user questions)
#   updates  – facts whose value changes across sessions (knowledge-update)
#   events   – dated things the user did (temporal-reasoning)
#   counts   – activities the user tallies per session (multi-session sums)
#   recs     – things the assistant recommends by name (single-session-assistant)
#   absent   – facts of a sibling entity never mentioned (abstention)
#   replies  – assistant paragraphs; ``{rec}`` is filled with a named recommendation
# Values are split into TRAIN and HELDOUT pools so validation uses unseen names.

REFUSAL = "That information is not in our previous conversations."

GENERIC_REPLIES = [
    "That sounds like a solid plan. The main thing is consistency: pick a routine you can keep on an ordinary week, not just a good one, and adjust it every few weeks based on what actually happened rather than what you intended. Keep a short log, even one line a day, so you can see patterns you would otherwise forget. And give yourself a clear, small next step for tomorrow, so the decision is already made when the day gets busy.",
    "Happy to help with that. Before changing anything, it is worth separating what is working from what merely feels familiar. Write down the two or three things that are going well, then the one thing that keeps getting in the way. Most of the time the fix is removing a single friction point rather than adding a new system. If you tell me more about where the day usually breaks down, I can suggest something specific.",
    "Good question, and the honest answer is that it depends on what you want out of it. If the goal is enjoyment, protect the parts you like and let the rest be imperfect. If the goal is progress, measure one thing and leave the others alone for a month. Trying to optimise everything at once is the fastest way to lose interest, so choose the one metric that matters most to you right now.",
    "Thanks for the update, that is real progress. The next plateau usually comes from doing the same thing at the same intensity, so introduce one small variation: a different time of day, a slightly harder version, or a new environment. Keep the change small enough that it does not threaten the habit itself. If it helps, I can sketch a two-week plan with one variation per week.",
    "I would keep it simple. Make a short list of what you already have, decide what is genuinely missing, and only then look at buying anything. Most people find that two or three good basics cover ninety percent of what they do, and the rest is nice to have. Set a budget before you browse so the decision is made with a clear head rather than in the moment.",
    "It is normal for motivation to dip after the first few weeks. Rather than waiting for it to return, lower the bar for a bad day: a five-minute version still counts and keeps the chain unbroken. Pair the activity with something you already do daily, so the cue is automatic. And tell one person about your goal; a little accountability goes a long way.",
    "That is a reasonable concern. I would start by checking the basics that are easy to verify, then move to the less likely causes. Write down what you observe each time it happens, including the time of day and what came just before, because the pattern often reveals the cause faster than any single test. If it persists for more than a week or two, it is worth asking a professional.",
    "Nice, that is exactly the kind of detail that makes planning easier. Block the time in your calendar now so it does not get taken by something urgent later, and prepare whatever you need the evening before. Having the first step ready removes most of the resistance. Let me know how it goes and we can refine the plan afterwards.",
]

DOMAINS: dict[str, dict] = {
    "pets": {
        "attrs": {
            "cat_name": {
                "q": ["What is the name of my cat?", "What did I say my cat is called?"],
                "say": ["My cat {v} has been more playful lately, and I want to keep it that way.",
                        "I adopted a cat last year, her name is {v}, and she rules the apartment.",
                        "Quick background: my cat is called {v} and she is about three years old."],
                "train": ["Luna", "Mochi", "Pepper", "Olive", "Biscuit", "Nala", "Juniper", "Clementine"],
                "heldout": ["Marmalade", "Pickles", "Hazel", "Tofu"],
            },
            "vet_name": {
                "q": ["What is the name of my vet?", "Which vet did I say I take my cat to?"],
                "say": ["Our vet, {v}, said her teeth look fine but to watch her weight.",
                        "I take her to {v}, who has been great with nervous animals."],
                "train": ["Dr. Alvarez", "Dr. Okafor", "Dr. Lindqvist", "Dr. Bennett", "Dr. Morales", "Dr. Chen"],
                "heldout": ["Dr. Haddad", "Dr. Kowalski"],
            },
            "cat_breed": {
                "q": ["What breed is my cat?"],
                "say": ["She is a {v}, which apparently explains the talking.",
                        "For context, she is a {v} with a very strong opinion about breakfast time."],
                "train": ["Maine Coon", "Siamese", "Ragdoll", "British Shorthair", "Bengal"],
                "heldout": ["Abyssinian", "Scottish Fold"],
            },
        },
        "updates": {
            "cat_food": {
                "q_now": ["What brand of cat food am I currently feeding my cat?", "Which cat food do I use now?"],
                "q_prev": ["What brand of cat food was I using before I switched?"],
                "say_first": ["I have been feeding her {v} and she seems to like it."],
                "say_change": ["I switched her food to {v} after the vet suggested something lighter.",
                               "Update on the cat: she is on {v} now, the old food was upsetting her stomach."],
                "train": ["Purina Pro Plan", "Royal Canin", "Blue Buffalo", "Hill's Science Diet", "Wellness Core", "Iams"],
                "heldout": ["Orijen", "Nutro"],
            },
            "cat_weight": {
                "q_now": ["How much does my cat weigh now?", "What is my cat's current weight?"],
                "q_prev": ["What did my cat weigh before her most recent weigh-in?"],
                "say_first": ["At the last check-up she weighed {v}."],
                "say_change": ["Good news from the scale: she is down to {v} now.",
                               "She weighed in at {v} today, so the new routine is working."],
                "train": ["11 pounds", "12 pounds", "10 pounds", "13 pounds", "9 pounds"],
                "heldout": ["14 pounds", "8 pounds"],
            },
        },
        "events": {
            "vet_visit": {"name": "the vet visit", "say": ["I took her to the vet {d} for her annual check-up.",
                                                           "We had a vet appointment {d}, all clear."]},
            "cat_tree": {"name": "assembling the cat tree", "say": ["I finally assembled the new cat tree {d}.",
                                                                    "Spent {d} putting together a cat tree, she ignored it for an hour and then claimed it."]},
            "groomer": {"name": "the grooming appointment", "say": ["She had a grooming appointment {d} and tolerated it."]},
        },
        "counts": {
            "toys": {"unit": "cat toys", "verb": "buy", "q": ["How many cat toys have I bought in total across our chats?"],
                     "say": ["I bought {n} new toys for her this week, which is excessive, I know.",
                             "Picked up {n} toys at the pet store, she only likes the cheap ones."]},
            "vet_bills": {"unit": "dollars", "verb": "spend on vet bills", "money": True,
                          "q": ["How much have I spent on vet bills in total across our chats?"],
                          "say": ["The vet bill came to ${n} this time.", "Another ${n} at the vet, worth it though."]},
        },
        "recs": {
            "litter": {"q": ["What brand of cat litter did you recommend?"],
                       "train": ["World's Best Cat Litter", "Dr. Elsey's Ultra", "Arm & Hammer Clump & Seal", "Tidy Cats Naturally Strong"],
                       "heldout": ["Fresh Step Outstretch", "Boxiecat"]},
            "toy": {"q": ["Which cat toy did you suggest for keeping her busy?"],
                    "train": ["the Cat Dancer wand", "a Catit Senses circuit", "the Petstages Tower of Tracks", "a Frisco feather teaser"],
                    "heldout": ["the Yeowww! catnip banana", "a Trixie activity board"]},
        },
        "absent": [("What is the name of my dog?", "dog"), ("Which vet do I take my rabbit to?", "rabbit"),
                   ("What breed is my dog?", "dog")],
        "replies": [
            "Cats are creatures of routine, so most behaviour changes trace back to something that changed in the environment. Keep feeding and play times fixed, give her a high spot by a window, and add ten minutes of active play before the evening meal; it usually settles night-time zoomies. For litter, I would try {rec:litter}: it clumps well, controls odour and most cats accept it without a transition period. Scoop daily and change the whole box weekly.",
            "For weight, the biggest lever is measured portions rather than free feeding. Weigh the daily amount once with a kitchen scale, split it into two or three meals, and use a puzzle feeder for one of them so eating takes effort. Treats should stay under ten percent of calories. Re-weigh her every two weeks at the same time of day; a loss of about one percent of body weight per week is the safe pace.",
            "To keep her busy while you are out, rotate toys instead of leaving them all out, so each one feels new again. {rec:toy} tends to hold attention longer than plush mice, and a cardboard box with a few holes cut in it is free entertainment. Short, frequent play sessions beat one long one, and ending each session with a treat gives the hunt a satisfying finish.",
            "Vet visits go better with a little preparation: leave the carrier out for a few days with a blanket inside, feed a few treats in it, and cover it with a towel in the car. Bring a list of anything you noticed, however small, including changes in drinking, litter habits or vocalising. Ask about dental health and a baseline weight so you can track changes over the years.",
        ],
    },
    "fitness": {
        "attrs": {
            "gym_name": {
                "q": ["What is the name of the gym I go to?", "Which gym did I say I joined?"],
                "say": ["I joined {v} in January and I actually go, which is new for me.",
                        "My gym is {v}, a ten-minute walk from the apartment."],
                "train": ["Iron Works Gym", "Northside Fitness", "The Movement Lab", "Peak Performance Club", "Riverside Athletic", "Summit Strength"],
                "heldout": ["Granite Gym", "Harbor Fitness Collective"],
            },
            "shoe_brand": {
                "q": ["What brand are my running shoes?", "Which brand of running shoes do I wear?"],
                "say": ["I run in {v} shoes and my knees have been happier since.",
                        "Switched to {v} for running last spring and never looked back."],
                "train": ["Brooks", "Hoka", "Asics", "Saucony", "New Balance", "Nike"],
                "heldout": ["Altra", "On"],
            },
            "trainer_name": {
                "q": ["What is my personal trainer's name?"],
                "say": ["My trainer {v} has me doing more mobility work than I expected.",
                        "I started sessions with a trainer called {v} twice a month."],
                "train": ["Marcus", "Priya", "Dana", "Tomasz", "Keiko", "Andre"],
                "heldout": ["Sofia", "Ruben"],
            },
        },
        "updates": {
            "pb_5k": {
                "q_now": ["What is my current personal best for a 5K?", "What is my 5K personal best now?"],
                "q_prev": ["What was my 5K personal best before I improved it?"],
                "say_first": ["My 5K personal best is {v} at the moment."],
                "say_change": ["New personal best this morning: {v} for the 5K.",
                               "I shaved time off my 5K, it is {v} now."],
                "train": ["27 minutes", "26 minutes", "25 minutes", "24 minutes", "29 minutes", "28 minutes", "23 minutes"],
                "heldout": ["31 minutes", "22 minutes"],
            },
            "weekly_sessions": {
                "q_now": ["How many times a week do I work out now?", "What is my current number of workouts per week?"],
                "q_prev": ["How many times a week was I working out before I changed my schedule?"],
                "say_first": ["Right now I work out {v} a week."],
                "say_change": ["I moved up to {v} a week and it feels sustainable.",
                               "Schedule change: I am training {v} a week now."],
                "train": ["three times", "four times", "twice", "five times"],
                "heldout": ["six times", "once"],
            },
        },
        "events": {
            "race": {"name": "the charity 5K", "say": ["I ran the charity 5K {d} and did not walk once.",
                                                       "The charity 5K was {d}, cold but fun."]},
            "first_class": {"name": "the first spin class", "say": ["I took my first spin class {d} and could barely climb the stairs after."]},
            "hike": {"name": "the hike to the ridge", "say": ["Did the ridge hike {d}, about nine miles with a lot of climbing."]},
        },
        "counts": {
            "miles": {"unit": "miles", "verb": "run", "q": ["How many miles have I run in total across our chats?"],
                      "say": ["I ran {n} miles this week, which is a record for me.",
                              "Logged {n} miles of running since we last talked."]},
            "classes": {"unit": "fitness classes", "verb": "attend", "q": ["How many fitness classes have I attended in total across our chats?"],
                        "say": ["I made it to {n} classes this week.", "Went to {n} classes at the gym since last time."]},
        },
        "recs": {
            "app": {"q": ["Which stretching app did you recommend?"],
                    "train": ["Pliability", "StretchIt", "Bend", "GOWOD"], "heldout": ["Stretchly", "FlexMate"]},
            "plan": {"q": ["What training plan did you recommend for the 5K?"],
                     "train": ["the Hal Higdon novice plan", "the Couch to 5K program", "the Nike Run Club 5K plan", "the Runna beginner block"],
                     "heldout": ["the Garmin Coach 5K plan", "the Jack Daniels 2Q plan"]},
        },
        "absent": [("What is my swim coach's name?", "swim coach"), ("What is my current personal best for a marathon?", "marathon"),
                   ("Which brand are my cycling shoes?", "cycling shoes")],
        "replies": [
            "The fastest way to improve a 5K time is not more hard running but more easy running plus one quality session a week. Keep most runs at a pace where you can speak in full sentences, add one session of intervals or a tempo, and let the long run grow slowly. {rec:plan} lays this out week by week and is a good fit for where you are. Sleep and an easy week every fourth week matter more than any single workout.",
            "Soreness after a new class is normal for the first two or three sessions and then fades. Gentle movement the next day helps more than resting completely, and a few minutes of stretching the big muscle groups in the evening makes a difference. If you want guidance, {rec:app} has short routines sorted by body part and takes about ten minutes. Hydration and protein within a couple of hours of the session also help recovery.",
            "Four sessions a week is a good structure: two strength days, one interval day and one longer easy day. The order matters less than keeping a rest day between the two hardest ones. Write the plan for the week on Sunday and treat the sessions as appointments. If a week goes wrong, do not try to make up the missed sessions; just resume the plan where the calendar says you should be.",
            "For running shoes the rule of thumb is to replace them every three to five hundred miles, sooner if the midsole feels dead or you notice new aches. Keep the receipt date and track miles, even roughly, so you know when you are close. Rotating two pairs extends the life of both and lets the foam recover between runs.",
        ],
    },
    "cooking": {
        "attrs": {
            "signature_dish": {
                "q": ["What is my signature dish?", "Which dish did I say is my go-to for guests?"],
                "say": ["My go-to dish for guests is {v}, it never fails.",
                        "If I have people over I make {v}, everyone asks for the recipe."],
                "train": ["lemon risotto", "chicken tikka masala", "beef bourguignon", "shakshuka", "mushroom lasagna", "pad thai", "ratatouille"],
                "heldout": ["bibimbap", "coq au vin"],
            },
            "new_appliance": {
                "q": ["What kitchen appliance did I buy recently?", "Which appliance did I say I just got?"],
                "say": ["I just bought {v} and I am still figuring out what it is good for.",
                        "New in the kitchen: {v}. Any ideas on what to try first?"],
                "train": ["an air fryer", "an Instant Pot", "a stand mixer", "a sous vide circulator", "a bread machine", "a food processor"],
                "heldout": ["a rice cooker", "a pizza oven"],
            },
            "farmers_market": {
                "q": ["Which farmers market do I shop at?"],
                "say": ["I get most of my vegetables at {v} on Saturday mornings.",
                        "The market I go to is {v}, it is small but the produce is great."],
                "train": ["the Riverside Farmers Market", "the Union Square Greenmarket", "the Oak Street Market", "the Hillcrest Farmers Market"],
                "heldout": ["the Maple Grove Market", "the Bayfront Market"],
            },
        },
        "updates": {
            "coffee_ratio": {
                "q_now": ["What coffee-to-water ratio do I use now for my pour-over?"],
                "q_prev": ["What coffee-to-water ratio was I using before I changed it?"],
                "say_first": ["For pour-over I use {v} and it tastes right to me."],
                "say_change": ["I changed my pour-over ratio to {v}, much better balance.",
                               "After some experimenting I settled on {v} for the pour-over."],
                "train": ["1 to 15", "1 to 16", "1 to 17", "1 to 14", "1 to 18"],
                "heldout": ["1 to 13", "1 to 19"],
            },
            "bread_flour": {
                "q_now": ["Which flour am I using for my sourdough now?"],
                "q_prev": ["Which flour was I using for sourdough before I switched?"],
                "say_first": ["I bake my sourdough with {v} flour."],
                "say_change": ["I switched my sourdough to {v} flour and the crumb is more open.",
                               "Trying {v} flour for the sourdough from now on."],
                "train": ["King Arthur bread", "Bob's Red Mill", "Caputo", "Central Milling", "Gold Medal"],
                "heldout": ["Janie's Mill", "Anson Mills"],
            },
        },
        "events": {
            "dinner_party": {"name": "the dinner party", "say": ["I hosted a dinner party {d} for eight people and nothing burned.",
                                                                 "The dinner party was {d}; the dessert was the hit."]},
            "cooking_class": {"name": "the cooking class", "say": ["I took a cooking class {d}, we made fresh pasta from scratch."]},
            "first_sourdough": {"name": "baking the first sourdough loaf", "say": ["I baked my first sourdough loaf {d}, dense but edible."]},
        },
        "counts": {
            "new_recipes": {"unit": "new recipes", "verb": "try", "q": ["How many new recipes have I tried in total across our chats?"],
                            "say": ["I tried {n} new recipes this week.", "Cooked {n} recipes I had never made before since we last talked."]},
            "loaves": {"unit": "loaves of bread", "verb": "bake", "q": ["How many loaves of bread have I baked in total across our chats?"],
                       "say": ["Baked {n} loaves this weekend.", "I have baked {n} loaves since last time, the freezer is full."]},
        },
        "recs": {
            "recipe": {"q": ["Which recipe did you suggest I try first?"],
                       "train": ["crispy chickpeas", "a whole roast chicken", "garlic butter shrimp", "honey-glazed carrots", "a basic focaccia"],
                       "heldout": ["miso-glazed eggplant", "chicken shawarma"]},
            "knife": {"q": ["Which chef's knife did you recommend?"],
                      "train": ["the Victorinox Fibrox 8-inch", "the Mac MTH-80", "the Wüsthof Classic 8-inch", "the Tojiro DP gyuto"],
                      "heldout": ["the Misono UX10", "the Global G-2"]},
        },
        "absent": [("Which butcher do I buy meat from?", "butcher"), ("What is my favourite wine?", "wine"),
                   ("Which grill did I buy?", "grill")],
        "replies": [
            "A new appliance is easiest to learn with one forgiving recipe you make three times. For this one I would start with {rec:recipe}: it shows what the machine does well and the timing is hard to get wrong. Once you have a feel for it, move to the recipes you actually want to cook. Keep the manual's temperature chart somewhere visible for the first month.",
            "For a dinner party the trick is choosing dishes that are done before guests arrive. Pick one thing that finishes in the oven, one cold dish and a dessert made the day before, and write a timeline backwards from serving time. Set the table in the afternoon. Your guests will remember the mood far more than whether the sauce was perfect.",
            "A good knife changes everything about prep. If you want one knife that does most jobs, {rec:knife} is the usual recommendation: it holds an edge, is comfortable for long sessions and is not precious about being used. Hone it before each cooking session and get it sharpened properly every few months. A wooden board is kinder to the edge than glass or stone.",
            "Sourdough is mostly about temperature and time rather than technique. Keep the dough warm, around 24 to 26 degrees, during bulk fermentation and watch the dough rather than the clock: it should grow by about half and feel airy. A cold overnight proof in the fridge improves flavour and makes scoring easier. Bake hot with steam for the first twenty minutes.",
        ],
    },
    "reading": {
        "attrs": {
            "current_book": {
                "q": ["What book am I currently reading?", "Which book did I say I am in the middle of?"],
                "say": ["I am halfway through {v} and enjoying it more than I expected.",
                        "Currently reading {v}, mostly on the train."],
                "train": ["The Remains of the Day", "Pachinko", "The Name of the Wind", "Educated", "Circe", "The Overstory", "Klara and the Sun"],
                "heldout": ["Piranesi", "The Shadow of the Wind"],
            },
            "book_club": {
                "q": ["What is the name of my book club?"],
                "say": ["My book club, {v}, meets once a month at a café.",
                        "I joined a book club called {v} last autumn."],
                "train": ["Page Turners", "The Thursday Readers", "Chapter and Verse", "The Dog-Eared Society", "Spine Benders"],
                "heldout": ["The Margin Notes", "Last Chapter Club"],
            },
            "favorite_author": {
                "q": ["Who is my favourite author?"],
                "say": ["My favourite author is {v}, I have read almost everything they wrote.",
                        "If I had to pick one author it would be {v}."],
                "train": ["Ursula K. Le Guin", "Kazuo Ishiguro", "Hilary Mantel", "Haruki Murakami", "Toni Morrison", "Terry Pratchett"],
                "heldout": ["Octavia Butler", "Italo Calvino"],
            },
        },
        "updates": {
            "pages_read": {
                "q_now": ["How many pages of my current book have I read so far?"],
                "q_prev": ["How many pages had I read at the previous update, before the latest one?"],
                "say_first": ["I am on page {v} of it right now."],
                "say_change": ["Progress report: I am on page {v} now.", "Made it to page {v} this week."],
                "train": ["120", "180", "240", "300", "90", "210", "150"],
                "heldout": ["75", "330"],
            },
            "reading_goal": {
                "q_now": ["What is my current reading goal for the year?"],
                "q_prev": ["What was my reading goal before I changed it?"],
                "say_first": ["My goal this year is {v} books."],
                "say_change": ["I raised my yearly goal to {v} books.", "Revised the reading goal to {v} books for the year."],
                "train": ["24", "30", "36", "40", "20", "50"],
                "heldout": ["12", "60"],
            },
        },
        "events": {
            "club_meeting": {"name": "the book club meeting", "say": ["Book club met {d} and we argued about the ending for an hour.",
                                                                      "The club meeting was {d}, good turnout."]},
            "author_talk": {"name": "the author talk at the library", "say": ["I went to an author talk at the library {d}."]},
            "finished_book": {"name": "finishing the book", "say": ["Finished the book {d}, stayed up too late to do it."]},
        },
        "counts": {
            "books": {"unit": "books", "verb": "finish", "q": ["How many books have I finished in total across our chats?"],
                      "say": ["I finished {n} books this month.", "Since we last spoke I finished {n} books."]},
            "bookshop_spend": {"unit": "dollars", "verb": "spend at bookshops", "money": True,
                               "q": ["How much have I spent at bookshops in total across our chats?"],
                               "say": ["Spent ${n} at the bookshop, no regrets.", "Another ${n} on books this week."]},
        },
        "recs": {
            "book": {"q": ["Which book did you recommend I read next?"],
                     "train": ["The Left Hand of Darkness", "Wolf Hall", "A Gentleman in Moscow", "Station Eleven", "The Sparrow", "Beloved"],
                     "heldout": ["Hyperion", "The Goldfinch"]},
            "reading_app": {"q": ["Which app did you suggest for tracking my reading?"],
                            "train": ["StoryGraph", "Goodreads", "Bookly", "Literal"], "heldout": ["Basmo", "Reading List"]},
        },
        "absent": [("What is the name of my writing group?", "writing group"), ("Which audiobook narrator did I say I like?", "audiobook narrator"),
                   ("Which library branch do I go to?", "library branch")],
        "replies": [
            "Based on what you have liked, I would go to {rec:book} next. It has the same patience with character and a setting that rewards slow reading, and it is short enough to finish before your next meeting. If you want to keep a record, {rec:reading_app} makes it painless to log pages and see how much you actually read in a month, which is motivating in itself.",
            "Reading goals work best when they describe time rather than books: twenty minutes before bed every night produces more finished books than any number on a list, and it does not punish you for choosing a long one. Keep the next book ready on the nightstand so there is no gap between finishing one and starting another; the gap is where streaks die.",
            "Book clubs survive on two things: a book everyone can finish in a month and a host who asks one real question. For the next pick, {rec:book} divides opinion in a productive way and has enough plot that people who fell behind can still join in. Rotate who chooses so the club does not become one person's reading list.",
            "If you are stuck in a book, give it fifty pages and then decide; abandoning it is allowed. Alternating a demanding book with a light one keeps momentum, and audiobooks on the commute count. For long novels, a bookmark with a few names and dates written on it saves a lot of flipping back.",
        ],
    },
    "travel": {
        "attrs": {
            "last_trip": {
                "q": ["Where did I go on my last trip?", "Which city did I say I just visited?"],
                "say": ["I just got back from {v} and I am still thinking about the food.",
                        "My last trip was to {v}, four days, not enough."],
                "train": ["Lisbon", "Kyoto", "Mexico City", "Copenhagen", "Istanbul", "Montreal", "Cape Town"],
                "heldout": ["Hanoi", "Porto"],
            },
            "airline": {
                "q": ["Which airline did I fly with on my last trip?"],
                "say": ["I flew {v}, the seats were fine but the food was not.",
                        "Flew with {v} this time, mainly because of the schedule."],
                "train": ["Delta", "United", "Lufthansa", "KLM", "JetBlue", "Air Canada"],
                "heldout": ["Qatar Airways", "Alaska Airlines"],
            },
            "hotel": {
                "q": ["What was the name of the hotel I stayed at?"],
                "say": ["We stayed at {v}, right by the old town.",
                        "The hotel was {v}, small, with a very good breakfast."],
                "train": ["the Hotel Avenida", "the Grand Harbor Inn", "the Maple Court Hotel", "the Lantern House", "the Riverside Lodge"],
                "heldout": ["the Blue Door Hotel", "the Orchard Suites"],
            },
        },
        "updates": {
            "next_destination": {
                "q_now": ["Where am I planning to go on my next trip?", "What is my current plan for the next trip destination?"],
                "q_prev": ["Where was I planning to go before I changed my next trip?"],
                "say_first": ["Next trip I am planning {v}, probably in the spring."],
                "say_change": ["Change of plans: the next trip is {v} instead.",
                               "I rebooked the next trip for {v}, flights were cheaper."],
                "train": ["Peru", "Japan", "Portugal", "Iceland", "Vietnam", "Greece", "Morocco"],
                "heldout": ["Norway", "Colombia"],
            },
            "trip_budget": {
                "q_now": ["What is my current budget for the next trip?"],
                "q_prev": ["What was my trip budget before I revised it?"],
                "say_first": ["I set a budget of ${v} for the trip."],
                "say_change": ["I raised the trip budget to ${v}.", "Revised the trip budget down to ${v}."],
                "train": ["1500", "2000", "2500", "3000", "1800", "2200"],
                "heldout": ["1200", "3500"],
            },
        },
        "events": {
            "flight_booked": {"name": "booking the flights", "say": ["I booked the flights {d}, finally.",
                                                                   "Flights booked {d}, so it is real now."]},
            "passport": {"name": "renewing my passport", "say": ["Renewed my passport {d}, the photo is terrible."]},
            "day_trip": {"name": "the day trip to the coast", "say": ["Did a day trip to the coast {d}, perfect weather."]},
        },
        "counts": {
            "cities": {"unit": "cities", "verb": "visit", "q": ["How many cities have I visited in total across our chats?"],
                       "say": ["Visited {n} cities on that trip.", "That was {n} cities in a week, too many."]},
            "flights": {"unit": "flights", "verb": "take", "q": ["How many flights have I taken in total across our chats?"],
                        "say": ["Took {n} flights this month for work.", "I was on {n} flights since we last talked."]},
        },
        "recs": {
            "neighborhood": {"q": ["Which neighbourhood did you recommend I stay in?"],
                             "train": ["Alfama", "Gion", "Roma Norte", "Nørrebro", "Kadıköy", "Le Plateau"],
                             "heldout": ["Ribeira", "Old Quarter"]},
            "packing_app": {"q": ["Which packing app did you suggest?"],
                            "train": ["PackPoint", "TripIt", "Wanderlog", "Packr"], "heldout": ["TripList", "Roadtrippers"]},
        },
        "absent": [("Which travel insurance did I buy?", "travel insurance"), ("What is the name of the cruise line I used?", "cruise"),
                   ("Which car rental company did I use?", "car rental")],
        "replies": [
            "For where to stay, I would look at {rec:neighborhood}: walkable, well connected and lively in the evening without being loud all night. Book somewhere with a kitchen if you plan more than four nights; breakfast at home saves money and time. Check the distance to the station on a map rather than trusting the listing's description.",
            "A loose plan beats a tight one. Pick one anchor per day, such as a museum with timed tickets or a lunch reservation, and leave the rest open. Download offline maps and the transit app before you land. {rec:packing_app} is handy for packing: it builds the list from the weather and your activities and remembers what you forgot last time.",
            "Budget trips are won on the big three: flights, lodging and transport between cities. Fly midweek, stay slightly outside the centre near a good transit line, and take trains or buses in daylight so you see something. Daily spending on food and tickets is easier to control once those three are fixed.",
            "Jet lag is manageable if you commit to the destination's clock from the first morning: get daylight early, keep meals on local time and avoid long naps. A short walk after landing helps more than anything else. If you arrive in the evening, stay up until a reasonable bedtime even if it is hard.",
        ],
    },
    "home": {
        "attrs": {
            "wall_color": {
                "q": ["What colour did I paint my living room?", "Which colour did I say I chose for the living room walls?"],
                "say": ["I painted the living room {v} and it changed the whole feel of the room.",
                        "The living room is now {v}; the old beige is gone."],
                "train": ["sage green", "warm white", "navy blue", "terracotta", "light grey", "pale yellow"],
                "heldout": ["dusty rose", "charcoal"],
            },
            "furniture_store": {
                "q": ["Where did I buy my new sofa?"],
                "say": ["The new sofa is from {v}, delivery took three weeks.",
                        "We got the sofa at {v} during their sale."],
                "train": ["IKEA", "West Elm", "Article", "Crate & Barrel", "Wayfair", "Burrow"],
                "heldout": ["Joybird", "Castlery"],
            },
            "plant": {
                "q": ["What plant did I bring home recently?"],
                "say": ["I brought home {v} and I am determined not to kill it.",
                        "New plant: {v}. It sits by the east window."],
                "train": ["a monstera", "a fiddle-leaf fig", "a snake plant", "a pothos", "a peace lily", "a rubber plant"],
                "heldout": ["a bird of paradise", "a calathea"],
            },
        },
        "updates": {
            "sneaker_storage": {
                "q_now": ["Where do I keep my old sneakers now?"],
                "q_prev": ["Where did I keep my old sneakers before I moved them?"],
                "say_first": ["I keep my old sneakers {v}, which is not ideal."],
                "say_change": ["I moved the old sneakers {v} to free up space.",
                               "The sneakers now live {v}."],
                "train": ["under the bed", "in a shoe rack in the closet", "in a box in the garage", "on a rack by the door", "in the hallway cupboard"],
                "heldout": ["in a basket under the stairs", "on the balcony shelf"],
            },
            "thermostat": {
                "q_now": ["What temperature is my thermostat set to now?"],
                "q_prev": ["What was my thermostat set to before I changed it?"],
                "say_first": ["I keep the thermostat at {v} degrees."],
                "say_change": ["I turned the thermostat down to {v} degrees to save on the bill.",
                               "Set the thermostat to {v} degrees after reading about heating costs."],
                "train": ["68", "70", "66", "72", "65", "69"],
                "heldout": ["64", "73"],
            },
        },
        "events": {
            "repaint": {"name": "repainting the bedroom", "say": ["I repainted the bedroom {d}, two coats, sore arms.",
                                                                  "Spent {d} repainting the bedroom."]},
            "bookshelf": {"name": "assembling the bookshelf", "say": ["Assembled the new bookshelf {d}, only one screw left over."]},
            "plumber": {"name": "the plumber's visit", "say": ["The plumber came {d} to fix the kitchen tap."]},
        },
        "counts": {
            "boxes": {"unit": "boxes", "verb": "declutter", "q": ["How many boxes have I decluttered in total across our chats?"],
                      "say": ["Cleared out {n} boxes from the garage this weekend.", "Decluttered {n} boxes since last time."]},
            "repairs": {"unit": "dollars", "verb": "spend on home repairs", "money": True,
                        "q": ["How much have I spent on home repairs in total across our chats?"],
                        "say": ["The repair cost ${n}.", "Another ${n} on repairs this month."]},
        },
        "recs": {
            "sealant": {"q": ["Which sealant did you recommend for the bathroom?"],
                        "train": ["GE Advanced Silicone", "DAP Kwik Seal Ultra", "Gorilla 100% Silicone", "Loctite Polyseamseal"],
                        "heldout": ["Sashco Lexel", "Red Devil 0405"]},
            "organizer": {"q": ["Which closet organiser system did you suggest?"],
                          "train": ["the Elfa system", "ClosetMaid ShelfTrack", "the IKEA PAX wardrobe", "Rubbermaid Configurations"],
                          "heldout": ["the Algot system", "California Closets"]},
        },
        "absent": [("Which electrician did I hire?", "electrician"), ("What colour did I paint the kitchen?", "kitchen"),
                   ("Where did I buy my dining table?", "dining table")],
        "replies": [
            "For caulking around a bath or sink, remove every bit of the old bead first, clean with isopropyl alcohol and let it dry completely. {rec:sealant} is the one I would use: it stays flexible, resists mould and can be smoothed with a wet finger. Tape both edges for a clean line and pull the tape before the sealant skins over, about ten minutes.",
            "Closet space is usually a height problem, not a width problem. Double hanging rails for shirts and trousers free up a surprising amount, and shelves above the rail take folded items you rarely need. {rec:organizer} is modular, so you can start with one wall and add pieces later. Measure twice and sketch the layout before buying anything.",
            "When decluttering, work by category rather than by room so you see how much of each thing you own. Keep a donate box by the door and take it out as soon as it is full. The goal is not emptiness but knowing where everything is; if you can find anything in under a minute, the system is working.",
            "Plants mostly die of kindness. Water when the top inch of soil is dry rather than on a schedule, give them the brightest indirect light you have and rotate the pot a quarter turn each week so growth stays even. Yellow lower leaves usually mean too much water; crispy edges usually mean too little humidity.",
        ],
    },
    "work": {
        "attrs": {
            "job_title": {
                "q": ["What is my job title?", "What did I say my current role is?"],
                "say": ["I work as a {v}, mostly on internal tools.",
                        "My role is {v} at a mid-sized company."],
                "train": ["data analyst", "product manager", "software engineer", "UX designer", "marketing specialist", "project coordinator"],
                "heldout": ["research scientist", "technical writer"],
            },
            "manager_name": {
                "q": ["What is my manager's name?"],
                "say": ["My manager {v} is supportive but very hands-off.",
                        "I report to {v}, who joined the company last year."],
                "train": ["Rachel", "Daniel", "Amara", "Victor", "Ingrid", "Samir"],
                "heldout": ["Noor", "Felix"],
            },
            "company": {
                "q": ["What company do I work for?"],
                "say": ["I am at {v}, in the Boston office.",
                        "The company is {v}; we make logistics software."],
                "train": ["Northwind Analytics", "BrightPath Software", "Meridian Labs", "Cobalt Systems", "Harbor Logistics", "Vantage Media"],
                "heldout": ["Quillstone", "Ardent Robotics"],
            },
        },
        "updates": {
            "team_size": {
                "q_now": ["How many people are on my team now?", "What is the current size of my team?"],
                "q_prev": ["How many people were on my team before it changed size?"],
                "say_first": ["My team is {v} people at the moment."],
                "say_change": ["We hired, so the team is {v} people now.", "After the reorg my team is {v} people."],
                "train": ["four", "five", "six", "seven", "eight", "three", "nine"],
                "heldout": ["ten", "two"],
            },
            "office_days": {
                "q_now": ["How many days a week do I go into the office now?"],
                "q_prev": ["How many office days a week did I have before the policy changed?"],
                "say_first": ["I go into the office {v} a week."],
                "say_change": ["New policy: I am in the office {v} a week now.", "They changed it, so I am in {v} a week."],
                "train": ["two days", "three days", "one day", "four days"],
                "heldout": ["five days", "zero days"],
            },
        },
        "events": {
            "presentation": {"name": "the quarterly presentation", "say": ["I gave the quarterly presentation {d} and it went better than I feared.",
                                                                           "The quarterly presentation was {d}; no hard questions."]},
            "started_job": {"name": "starting the new job", "say": ["I started the new job {d}, still learning names."]},
            "review": {"name": "my performance review", "say": ["Had my performance review {d}, mostly positive."]},
        },
        "counts": {
            "projects": {"unit": "projects", "verb": "complete", "q": ["How many projects have I completed in total across our chats?"],
                         "say": ["Wrapped up {n} projects this month.", "I completed {n} projects since we last talked."]},
            "interviews": {"unit": "interviews", "verb": "conduct", "q": ["How many interviews have I conducted in total across our chats?"],
                           "say": ["Did {n} candidate interviews this week.", "Conducted {n} interviews since last time."]},
        },
        "recs": {
            "tool": {"q": ["Which project-tracking tool did you recommend?"],
                     "train": ["Linear", "Asana", "Notion", "Trello", "Jira", "ClickUp"], "heldout": ["Basecamp", "Monday.com"]},
            "book": {"q": ["Which management book did you suggest I read?"],
                     "train": ["The Manager's Path", "Radical Candor", "High Output Management", "An Elegant Puzzle"],
                     "heldout": ["Turn the Ship Around!", "Multipliers"]},
        },
        "absent": [("What is the name of my mentor at work?", "mentor"), ("Which conference did I speak at?", "conference"),
                   ("What is my salary?", "salary")],
        "replies": [
            "For keeping a small team aligned, a lightweight tool beats a heavy process. {rec:tool} works well at your size: one board, a short weekly review and a rule that anything not on the board does not exist. Keep tasks small enough to finish in a few days so progress is visible, and write the definition of done on each one.",
            "A presentation lands when the first slide states the conclusion and the rest is evidence. Rehearse out loud at least twice, time it, and cut the slides you would skip if you ran short. Prepare the three questions you least want to be asked and answer them in the appendix. End with the decision you need from the room.",
            "Stepping into management is mostly about shifting from doing to enabling. {rec:book} is the book I would start with: practical, short chapters and honest about the parts that feel awkward at first. Hold regular one-on-ones that are the report's meeting, not yours, and write down what you commit to so you can follow through.",
            "Performance reviews go better with a running log. Note wins, feedback and problems as they happen so the review is a summary rather than a memory test. Ask for specific examples when feedback is vague, and agree on one or two concrete goals rather than a long list. Revisit the goals monthly so nothing is a surprise next time.",
        ],
    },
    "finance": {
        "attrs": {
            "bank": {
                "q": ["Which bank do I use for my main account?"],
                "say": ["My main account is with {v}, mostly out of habit.",
                        "I bank with {v}; the app is decent."],
                "train": ["Chase", "Ally", "Capital One", "Wells Fargo", "Charles Schwab", "SoFi"],
                "heldout": ["Discover", "Fidelity"],
            },
            "budget_app": {
                "q": ["Which budgeting app do I use?", "What app did I say I track my spending with?"],
                "say": ["I track everything in {v} and check it on Sundays.",
                        "I started using {v} for budgeting this year."],
                "train": ["YNAB", "Monarch Money", "Copilot", "Mint", "EveryDollar", "PocketGuard"],
                "heldout": ["Rocket Money", "Quicken Simplifi"],
            },
            "savings_goal": {
                "q": ["What am I saving up for?"],
                "say": ["The big goal is {v}, which is why I am being careful this year.",
                        "I am saving for {v}, slowly."],
                "train": ["a house deposit", "a new car", "a sabbatical", "an emergency fund", "a wedding", "a kitchen renovation"],
                "heldout": ["a boat", "graduate school"],
            },
        },
        "updates": {
            "monthly_budget": {
                "q_now": ["What is my current monthly grocery budget?"],
                "q_prev": ["What was my monthly grocery budget before I changed it?"],
                "say_first": ["My grocery budget is ${v} a month."],
                "say_change": ["I raised the grocery budget to ${v} a month, prices went up.",
                               "Cut the grocery budget to ${v} a month."],
                "train": ["400", "450", "500", "350", "550", "600"],
                "heldout": ["300", "650"],
            },
            "savings_rate": {
                "q_now": ["What percentage of my income am I saving now?"],
                "q_prev": ["What percentage was I saving before I changed it?"],
                "say_first": ["I save {v} percent of my income right now."],
                "say_change": ["I bumped my savings rate to {v} percent.", "Savings rate is {v} percent now after the raise."],
                "train": ["10", "15", "20", "12", "25", "18"],
                "heldout": ["8", "30"],
            },
        },
        "events": {
            "paid_card": {"name": "paying off the credit card", "say": ["I paid off the credit card {d}, finally at zero.",
                                                                        "Paid the card off in full {d}."]},
            "opened_account": {"name": "opening the savings account", "say": ["Opened a high-yield savings account {d}."]},
            "tax_filed": {"name": "filing my taxes", "say": ["Filed my taxes {d}, earlier than ever."]},
        },
        "counts": {
            "saved": {"unit": "dollars", "verb": "put into savings", "money": True,
                      "q": ["How much have I put into savings in total across our chats?"],
                      "say": ["Moved ${n} into savings this month.", "Put another ${n} into the savings account since last time."]},
            "subscriptions": {"unit": "subscriptions", "verb": "cancel", "q": ["How many subscriptions have I cancelled in total across our chats?"],
                              "say": ["Cancelled {n} subscriptions I forgot I had.", "Cut {n} more subscriptions this week."]},
        },
        "recs": {
            "fund": {"q": ["Which index fund did you mention as a common starting point?"],
                     "train": ["VTI", "VOO", "FXAIX", "SWTSX", "VTSAX"], "heldout": ["SCHB", "ITOT"]},
            "app": {"q": ["Which app did you recommend for tracking subscriptions?"],
                    "train": ["Rocket Money", "Bobby", "Subby", "TrackMySubs"], "heldout": ["Truebill", "Hiatus"]},
        },
        "absent": [("Which credit card do I use for travel?", "travel credit card"), ("Who is my financial advisor?", "financial advisor"),
                   ("What is my mortgage rate?", "mortgage")],
        "replies": [
            "A grocery budget holds when it is checked weekly rather than monthly. Divide the monthly figure by the number of shopping trips, keep a running total on your phone, and plan meals around what is already in the cupboard. Subscriptions are the other silent leak; {rec:app} lists every recurring charge in one place and makes cancelling a one-tap job.",
            "For long-term savings, most people do well with one broad, low-cost index fund and automatic monthly contributions. {rec:fund} is the kind of fund people usually mean when they say that: it tracks the whole market and the fee is tiny. The contribution amount matters far more than the fund choice, so set the transfer for the day after payday and leave it alone.",
            "Paying off a card is worth celebrating, and the next step is making sure it stays at zero: pay the statement balance in full each month and keep the card for the rewards. Redirect the old payment amount into savings so your spending does not quietly expand to fill the gap. An emergency fund of three months' expenses is the usual first target.",
            "Raising a savings rate is easiest right after a pay rise, before the new income becomes normal. Split any increase between spending and saving, and automate the saving part. Review the budget every quarter rather than every week; small tweaks are fine but constant tinkering tends to end in abandoning the system.",
        ],
    },
}

# Natural requests that open a user turn (the fact sentence is appended or prepended).
REQUESTS = {
    "pets": ["Any tips for keeping an indoor cat entertained?", "How do I get her to lose a bit of weight safely?",
             "What should I ask the vet about at the next visit?", "Is it worth getting a water fountain for a cat?"],
    "fitness": ["How should I structure my training week?", "Any advice on recovering from sore legs?",
                "How do I get faster at the 5K without getting injured?", "When should I replace my running shoes?"],
    "cooking": ["What should I cook first with it?", "Any tips for hosting a dinner without panicking?",
                "How do I get a more open crumb in sourdough?", "Is a good knife really worth the money?"],
    "reading": ["What should I read next?", "How do I keep a reading habit going?",
                "What makes a book club work?", "What do I do when a book is not grabbing me?"],
    "travel": ["Where should I stay?", "How do I plan a trip without over-planning?",
               "Any tricks for travelling on a budget?", "How do I handle jet lag?"],
    "home": ["How do I re-caulk the bathroom properly?", "Any ideas for getting more out of a small closet?",
             "How do I declutter without losing things I need?", "How often should I water it?"],
    "work": ["How do I keep a small team aligned?", "Any advice for presenting to leadership?",
             "What should I read before I start managing people?", "How do I prepare for a performance review?"],
    "finance": ["How do I stick to a grocery budget?", "Where should I start with investing?",
                "What should I do now that the card is paid off?", "How do I raise my savings rate without feeling it?"],
}

OPENERS = ["Hi again.", "Hello!", "Quick one.", "Hey, hope you are well.", "Back with another question.", "Hi there.", ""]
FOLLOW_UPS = ["Thanks, that helps.", "Got it, thank you.", "Makes sense.", "Great, I will try that.", "Perfect, thanks."]
FOLLOW_UP_REPLIES = ["You're welcome. Let me know how it goes.", "Glad it helps; feel free to come back with updates.",
                     "Any time. Good luck with it.", "Happy to help. Check in whenever you like."]

# ===================================================================== generator

DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"
SESSION_COUNT_WEIGHTS = {1: 35, 2: 50, 3: 8, 4: 4, 5: 2, 6: 1}  # matches the oracle set's mix
TYPES = ["single-session-user", "single-session-assistant", "multi-session", "temporal-reasoning",
         "knowledge-update", "abstention"]


def pick_values(pool: dict, split: str) -> list[str]:
    return pool["heldout"] if split == "val" else pool["train"]


def date_phrase(rng: random.Random, event: datetime, session: datetime) -> str:
    """Render the event date as the user would say it, relative or absolute."""
    delta = (session.date() - event.date()).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "yesterday"
    if delta <= 6 and rng.random() < 0.5:
        return f"{delta} days ago"
    if 2 <= delta <= 9 and rng.random() < 0.5:
        return "last " + event.strftime("%A")
    if delta % 7 == 0 and delta <= 28 and rng.random() < 0.5:
        return f"{delta // 7} week{'s' if delta > 7 else ''} ago"
    day = event.day
    suffix = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"on {event.strftime('%B')} {day}{suffix}"


def fmt_date(d: datetime) -> str:
    return d.strftime(DATE_FORMAT)


class HistoryBuilder:
    def __init__(self, rng: random.Random, split: str, history_id: str) -> None:
        self.rng, self.split, self.history_id = rng, split, history_id
        self.domains = rng.sample(sorted(DOMAINS), k=rng.choice([1, 2, 2, 3]))
        self.n_sessions = rng.choices(list(SESSION_COUNT_WEIGHTS), weights=list(SESSION_COUNT_WEIGHTS.values()))[0]
        start = datetime(2023, 1, 1) + timedelta(days=rng.randint(0, 300), hours=rng.randint(8, 22), minutes=rng.randint(0, 59))
        self.dates: list[datetime] = [start]
        for _ in range(self.n_sessions - 1):
            self.dates.append(self.dates[-1] + timedelta(days=rng.randint(2, 40), hours=rng.randint(-6, 6)))
        self.question_date = self.dates[-1] + timedelta(days=rng.randint(1, 20), hours=rng.randint(0, 6))
        self.sessions: list[list[dict]] = [[] for _ in range(self.n_sessions)]
        self.facts: list[dict] = []  # {kind, domain, key, value, session, date, ...}
        self.used_attr: set[tuple[str, str]] = set()
        self.used_rec: set[tuple[str, str]] = set()
        self.update_state: dict[tuple[str, str], list[tuple[str, int]]] = {}
        self.events: list[dict] = []
        self.counts: dict[tuple[str, str], list[tuple[int, int]]] = {}
        self.rec_values: dict[tuple[str, str], str] = {}
        self.main_domain = self.domains[0]
        self.main_count = (self.main_domain, rng.choice(sorted(DOMAINS[self.main_domain]["counts"])))

    # ---- fact sentences -------------------------------------------------
    def attr_sentence(self, domain: str, s: int) -> str | None:
        free = [k for k in DOMAINS[domain]["attrs"] if (domain, k) not in self.used_attr]
        if not free:
            return None
        key = self.rng.choice(free)
        spec = DOMAINS[domain]["attrs"][key]
        value = self.rng.choice(pick_values(spec, self.split))
        self.used_attr.add((domain, key))
        self.facts.append({"kind": "attr", "domain": domain, "key": key, "value": value, "session": s})
        return self.rng.choice(spec["say"]).format(v=value)

    def update_sentence(self, domain: str, s: int) -> str | None:
        key = self.rng.choice(sorted(DOMAINS[domain]["updates"]))
        spec = DOMAINS[domain]["updates"][key]
        history = self.update_state.setdefault((domain, key), [])
        if history and history[-1][1] == s:
            return None  # one value per session
        pool = [v for v in pick_values(spec, self.split) if v not in {h[0] for h in history}]
        if not pool:
            return None
        value = self.rng.choice(pool)
        history.append((value, s))
        self.facts.append({"kind": "update", "domain": domain, "key": key, "value": value, "session": s, "version": len(history)})
        template = spec["say_first"] if len(history) == 1 else spec["say_change"]
        return self.rng.choice(template).format(v=value)

    def event_sentence(self, domain: str, s: int) -> str | None:
        used = {(e["domain"], e["key"]) for e in self.events}
        free = [k for k in DOMAINS[domain]["events"] if (domain, k) not in used]
        if not free:
            return None
        key = self.rng.choice(free)
        spec = DOMAINS[domain]["events"][key]
        session_date = self.dates[s]
        lower = self.dates[s - 1] + timedelta(days=1) if s else session_date - timedelta(days=30)
        span = max(0, (session_date.date() - lower.date()).days)
        event_date = session_date - timedelta(days=self.rng.randint(0, span))
        event_date = event_date.replace(hour=12, minute=0)
        self.events.append({"domain": domain, "key": key, "name": spec["name"], "date": event_date, "session": s})
        self.facts.append({"kind": "event", "domain": domain, "key": key, "value": event_date.strftime("%Y-%m-%d"), "session": s})
        return self.rng.choice(spec["say"]).format(d=date_phrase(self.rng, event_date, session_date))

    def count_sentence(self, domain: str, s: int) -> str | None:
        key = self.rng.choice(sorted(DOMAINS[domain]["counts"]))
        spec = DOMAINS[domain]["counts"][key]
        tallies = self.counts.setdefault((domain, key), [])
        if tallies and tallies[-1][1] == s:
            return None
        n = self.rng.randint(20, 180) if spec.get("money") else self.rng.randint(2, 6)
        tallies.append((n, s))
        self.facts.append({"kind": "count", "domain": domain, "key": key, "value": n, "session": s})
        return self.rng.choice(spec["say"]).format(n=n)

    def rec_reply(self, domain: str, s: int, request_index: int) -> str:
        """The reply that answers request ``request_index``; ``{rec:key}`` slots name a recommendation once per history."""
        text = DOMAINS[domain]["replies"][request_index]

        def fill(match: re.Match) -> str:
            key = match.group(1)
            if (domain, key) in self.used_rec:
                return self.rec_values[(domain, key)]
            value = self.rng.choice(pick_values(DOMAINS[domain]["recs"][key], self.split))
            self.used_rec.add((domain, key))
            self.rec_values[(domain, key)] = value
            self.facts.append({"kind": "rec", "domain": domain, "key": key, "value": value, "session": s})
            return value

        return re.sub(r"\{rec:(\w+)\}", fill, text)

    # ---- session composition -------------------------------------------
    def count_sentence_main(self, domain: str, s: int) -> str | None:
        """Prefer the history's recurring count topic, so multi-session sums exist."""
        if self.main_count and self.main_count[0] == domain:
            key = self.main_count[1]
            spec = DOMAINS[domain]["counts"][key]
            tallies = self.counts.setdefault((domain, key), [])
            if tallies and tallies[-1][1] == s:
                return None
            n = self.rng.randint(20, 180) if spec.get("money") else self.rng.randint(2, 6)
            tallies.append((n, s))
            self.facts.append({"kind": "count", "domain": domain, "key": key, "value": n, "session": s})
            return self.rng.choice(spec["say"]).format(n=n)
        return self.count_sentence(domain, s)

    def build_session(self, s: int) -> None:
        # the main domain carries most sessions, so updates and counts can recur across sessions
        domain = self.main_domain if (s == 0 or self.rng.random() < 0.7) else self.rng.choice(self.domains)
        turns = self.rng.randint(2, 4)
        makers = [self.attr_sentence, self.update_sentence, self.event_sentence, self.count_sentence_main]
        request_order = self.rng.sample(range(len(REQUESTS[domain])), k=len(REQUESTS[domain]))
        for t in range(turns):
            parts = []
            opener = self.rng.choice(OPENERS) if t == 0 else ""
            n_facts = self.rng.choice([1, 1, 2]) if t == 0 else self.rng.choice([0, 1, 1])
            for maker in self.rng.sample(makers, k=len(makers)):
                if len(parts) >= n_facts:
                    break
                sentence = maker(domain, s)
                if sentence:
                    parts.append(sentence)
            if t > 0 and not parts and self.rng.random() < 0.5:
                user = self.rng.choice(FOLLOW_UPS)
                assistant = self.rng.choice(FOLLOW_UP_REPLIES)
            else:
                ri = request_order[t % len(request_order)]
                user = " ".join(x for x in [opener, *parts, REQUESTS[domain][ri]] if x)
                assistant = self.rec_reply(domain, s, ri)
            self.sessions[s].append({"role": "user", "content": user, "has_answer": False})
            self.sessions[s].append({"role": "assistant", "content": assistant, "has_answer": False})

    def build(self) -> None:
        for s in range(self.n_sessions):
            self.build_session(s)

    # ---- questions ----------------------------------------------------
    def questions(self) -> list[dict]:
        rng = self.rng
        out: list[dict] = []

        def rec(qtype: str, q: str, a: str, sessions: list[int]) -> dict:
            return {"question_type": qtype, "question": q, "answer": a, "answer_sessions": sessions}

        attrs = [f for f in self.facts if f["kind"] == "attr"]
        if attrs:
            f = rng.choice(attrs)
            out.append(rec("single-session-user", rng.choice(DOMAINS[f["domain"]]["attrs"][f["key"]]["q"]), f["value"], [f["session"]]))
        recs = [f for f in self.facts if f["kind"] == "rec"]
        if recs:
            f = rng.choice(recs)
            out.append(rec("single-session-assistant", rng.choice(DOMAINS[f["domain"]]["recs"][f["key"]]["q"]), f["value"], [f["session"]]))
        multi = [(k, v) for k, v in self.counts.items() if len(v) >= 2]
        if multi:
            (domain, key), tallies = rng.choice(multi)
            spec = DOMAINS[domain]["counts"][key]
            total = sum(n for n, _ in tallies)
            answer = f"${total}" if spec.get("money") else f"{total} {spec['unit']}"
            out.append(rec("multi-session", rng.choice(spec["q"]), answer, sorted({s for _, s in tallies})))
        if len(self.events) >= 2:
            a, b = rng.sample(self.events, 2)
            if a["date"] != b["date"]:
                kind = rng.random()
                first = a if a["date"] < b["date"] else b
                days = abs((a["date"].date() - b["date"].date()).days)
                if kind < 0.45:
                    q = f"Which happened first, {a['name']} or {b['name']}?"
                    out.append(rec("temporal-reasoning", q[0].upper() + q[1:], first["name"][0].upper() + first["name"][1:], sorted({a["session"], b["session"]})))
                else:
                    q = f"How many days passed between {first['name']} and {(b if first is a else a)['name']}?"
                    out.append(rec("temporal-reasoning", q[0].upper() + q[1:], f"{days} days", sorted({a["session"], b["session"]})))
        elif self.events:
            e = self.events[0]
            days = (self.question_date.date() - e["date"].date()).days
            q = f"How many days ago was {e['name']}?"
            out.append(rec("temporal-reasoning", q[0].upper() + q[1:], f"{days} days ago", [e["session"]]))
        updated = [(k, v) for k, v in self.update_state.items() if len(v) >= 2]
        if updated:
            (domain, key), versions = rng.choice(updated)
            spec = DOMAINS[domain]["updates"][key]
            if rng.random() < 0.6:
                out.append(rec("knowledge-update", rng.choice(spec["q_now"]), versions[-1][0], [versions[-1][1]]))
            else:
                out.append(rec("knowledge-update", rng.choice(spec["q_prev"]), versions[-2][0], [versions[-2][1]]))
        elif self.update_state:
            (domain, key), versions = rng.choice(sorted(self.update_state.items()))
            out.append(rec("knowledge-update", rng.choice(DOMAINS[domain]["updates"][key]["q_now"]), versions[-1][0], [versions[-1][1]]))
        if rng.random() < 0.3:  # LongMemEval has 6% abstention; with ~4 questions per history this gives ~8%
            domain = rng.choice(self.domains)
            q, _entity = rng.choice(DOMAINS[domain]["absent"])
            out.append(rec("abstention", q, REFUSAL, []))
        rng.shuffle(out)
        return out


def build_history(rng: random.Random, split: str, index: int) -> list[dict]:
    history_id = f"{split}_{index:05d}"
    builder = HistoryBuilder(rng, split, history_id)
    builder.build()
    qs = builder.questions()
    session_ids = [f"{history_id}_s{s + 1}" for s in range(builder.n_sessions)]
    records = []
    for qi, q in enumerate(qs):
        records.append({
            "question_id": f"{history_id}_q{qi}" + ("_abs" if q["question_type"] == "abstention" else ""),
            "history_id": history_id,
            "question_type": q["question_type"],
            "question": q["question"],
            "answer": q["answer"],
            "question_date": fmt_date(builder.question_date),
            "haystack_dates": [fmt_date(d) for d in builder.dates],
            "haystack_session_ids": session_ids,
            "haystack_sessions": builder.sessions,
            "answer_session_ids": [session_ids[s] for s in q["answer_sessions"]],
            "facts": builder.facts,
        })
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=6000)
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "splits": {}}
    for split, n in (("train", args.train), ("val", args.val)):
        rng = random.Random(f"{args.seed}-{split}")
        path = args.out / f"{split}.jsonl"
        n_q, by_type = 0, {}
        with path.open("w", encoding="utf-8") as f:
            for i in range(n):
                for r in build_history(rng, split, i):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_q += 1
                    by_type[r["question_type"]] = by_type.get(r["question_type"], 0) + 1
        manifest["splits"][split] = {"histories": n, "questions": n_q, "by_type": by_type,
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(split, manifest["splits"][split])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
