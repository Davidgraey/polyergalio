"""Words and phrases the text and decision generators build from."""
from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass(frozen=True)
class Theme:
    """
    Parameters
    ----------
    agents, objects : nouns that act and are acted on
    verbs : transitive verbs
    places : prepositional phrases
    routines : ordered steps an agent carries out, one tuple per routine
    """
    agents: tuple
    verbs: tuple
    objects: tuple
    places: tuple
    routines: tuple


@dataclass(frozen=True)
class Lexicon:
    """
    Parameters
    ----------
    themes : name -> Theme; a sentence or story stays within one
    """
    determiners: tuple
    adjectives: tuple
    adverbs: tuple
    conjunctions: tuple
    themes: dict = field(default_factory=dict)

    def limit(self, num_themes: Optional[int] = None, words_per_class: Optional[int] = None) -> "Lexicon":
        """The first num_themes themes and the first words_per_class words of every class; None keeps all."""
        def cut(words: tuple) -> tuple:
            return words[:words_per_class]

        themes = {
            name: replace(theme, agents=cut(theme.agents), verbs=cut(theme.verbs), objects=cut(theme.objects),
                          places=cut(theme.places))
            for name, theme in list(self.themes.items())[:num_themes]
        }
        return Lexicon(cut(self.determiners), cut(self.adjectives), cut(self.adverbs), cut(self.conjunctions), themes)

    def items(self) -> tuple:
        """Every object noun once, one theme after another in turn, so a prefix covers every theme."""
        columns = [theme.objects for theme in self.themes.values()]
        longest = max(map(len, columns))
        return tuple(dict.fromkeys(words[i] for i in range(longest) for words in columns if i < len(words)))


LEXICON = Lexicon(
    determiners=("the", "this", "that", "every", "one", "each", "another", "some"),
    adjectives=(
        "small", "large", "quiet", "loud", "young", "old", "tired", "happy", "careful", "clumsy", "clever", "patient",
        "nervous", "cheerful", "gentle", "stubborn", "curious", "proud", "hungry", "sleepy", "brave", "polite",
        "honest", "busy", "lonely", "tall", "short", "thin", "silent", "noisy", "lazy", "eager", "humble", "wealthy",
        "poor", "famous", "foolish", "wise", "angry", "calm", "anxious", "friendly", "rude", "skilled", "grumpy",
        "restless", "weary", "bold", "shy", "modest", "reckless", "thoughtful", "jealous", "loyal", "timid", "fierce",
        "graceful", "awkward", "ambitious", "distracted", "determined", "mysterious", "forgetful", "generous",
    ),
    adverbs=(
        "today", "slowly", "quickly", "quietly", "again", "twice", "at dawn", "at noon", "after dark", "every week",
        "with care", "in silence", "before lunch", "without help", "in the rain", "all morning", "at midnight",
        "in a hurry", "with pride", "once more", "by accident", "on purpose", "for hours", "without warning",
        "in the snow", "before winter", "every morning", "all night", "at sunset", "for the last time",
        "by candlelight", "on monday", "with both hands", "in secret", "after breakfast", "for a friend",
        "without a word", "in spring", "by moonlight", "against all advice",
    ),
    conjunctions=(
        "and", "while", "but", "before", "after", "because", "until", "so", "although", "whenever", "since", "yet",
        "unless", "though",
    ),
    themes={
        "farm": Theme(
            agents=(
                "farmer", "shepherd", "milkmaid", "ploughman", "goat", "rooster", "horse", "beekeeper", "cowherd",
                "scarecrow", "piglet", "donkey", "stableboy", "dairymaid", "sheepdog", "orchardist",
            ),
            verbs=(
                "feeds", "herds", "milks", "gathers", "chases", "brushes", "counts", "guards", "shears", "harvests",
                "waters", "saddles", "plants", "stacks", "sells", "rescues",
            ),
            objects=(
                "hay", "sheep", "bucket", "tractor", "egg", "fence", "pumpkin", "honey", "corn", "lamb", "saddle",
                "wagon", "turnip", "scythe", "wheat", "wool",
            ),
            places=(
                "in the barn", "by the stable", "across the meadow", "behind the henhouse", "beside the silo",
                "under the haystack", "along the furrow", "at the edge of the field",
            ),
            routines=(
                ("wakes before sunrise", "opens the barn", "feeds the hens", "milks the cow", "carries the pails",
                 "mends the gate", "rakes the straw", "rests in the shade"),
                ("finds a seed", "digs a hole", "plants the seed", "waters the ground", "waits for rain",
                 "pulls the weeds", "picks a flower", "fills a basket"),
                ("takes the shears", "calls the sheep", "clips the wool", "fills the sacks", "loads the wagon",
                 "drives to the mill", "sells the fleece", "counts the lambs"),
            ),
        ),
        "harbour": Theme(
            agents=(
                "sailor", "captain", "fisherman", "diver", "gull", "pilot", "dockhand", "smuggler", "navigator",
                "pirate", "seal", "lifeguard", "shipwright", "stowaway", "admiral", "pelican",
            ),
            verbs=(
                "hauls", "ties", "paints", "launches", "loads", "steers", "salvages", "lowers", "anchors", "scrubs",
                "rows", "tows", "repairs", "unloads", "spots", "sinks",
            ),
            objects=(
                "net", "anchor", "rope", "boat", "crate", "lantern", "sail", "barrel", "oar", "compass", "mast", "buoy",
                "harpoon", "canoe", "oyster", "hull",
            ),
            places=(
                "on the pier", "near the lighthouse", "beyond the reef", "below the deck", "along the breakwater",
                "inside the cabin", "across the bay", "on the slipway",
            ),
            routines=(
                ("checks the weather", "unties the boat", "raises the sail", "leaves the harbour", "casts the net",
                 "waits for a bite", "hauls in the catch", "sails back home"),
                ("puts on a mask", "breathes in deeply", "jumps overboard", "swims to the wreck", "opens a chest",
                 "grabs a coin", "kicks to the surface", "climbs the ladder"),
                ("sees a storm", "sounds the horn", "lowers the sails", "bails the water", "ties down the cargo",
                 "prays for daylight", "spots the shore", "drops the anchor"),
            ),
        ),
        "market": Theme(
            agents=(
                "merchant", "baker", "butcher", "customer", "thief", "florist", "grocer", "porter", "cobbler",
                "jeweller", "peddler", "tailor", "shopkeeper", "fishmonger", "beggar", "auctioneer",
            ),
            verbs=(
                "sells", "weighs", "buys", "wraps", "steals", "trades", "orders", "tastes", "displays", "counts",
                "returns", "packs", "inspects", "haggles over", "unwraps", "donates",
            ),
            objects=(
                "bread", "cheese", "apple", "carpet", "spice", "candle", "melon", "ribbon", "scarf", "necklace", "pear",
                "olive", "basket", "perfume", "umbrella", "sandal",
            ),
            places=(
                "at the corner stall", "under the awning", "beside the fountain", "along the arcade",
                "behind the counter", "near the entrance", "between the barrows", "on the cobbles",
            ),
            routines=(
                ("opens the shop", "sweeps the floor", "hangs the sign", "greets a customer", "wraps a parcel",
                 "counts the coins", "closes the shutters", "walks home"),
                ("writes a list", "takes a basket", "walks to the market", "smells the peaches", "asks the price",
                 "pays the seller", "packs the fruit", "returns to the kitchen"),
                ("unrolls a blanket", "sets out the rings", "polishes the silver", "calls to the crowd",
                 "shows a bracelet", "haggles for an hour", "makes a sale", "buys a hot meal"),
            ),
        ),
        "workshop": Theme(
            agents=(
                "carpenter", "blacksmith", "tinker", "apprentice", "engineer", "potter", "weaver", "clockmaker",
                "joiner", "locksmith", "plumber", "glassblower", "mechanic", "upholsterer", "cooper", "sculptor",
            ),
            verbs=(
                "builds", "sharpens", "repairs", "measures", "polishes", "bends", "welds", "carves", "assembles",
                "sands", "solders", "drills", "oils", "paints", "tightens", "dismantles",
            ),
            objects=(
                "chair", "hammer", "clock", "hinge", "wheel", "kettle", "ladder", "chisel", "drawer", "spanner", "lock",
                "cabinet", "bolt", "vase", "saw", "pulley",
            ),
            places=(
                "at the workbench", "beside the furnace", "over the anvil", "among the shavings", "under the skylight",
                "next to the lathe", "on the sawdust", "behind the toolbox",
            ),
            routines=(
                ("draws a plan", "chooses the timber", "measures each plank", "saws the wood", "sands the edges",
                 "glues the joints", "hammers the pegs", "varnishes the chair"),
                ("lights the forge", "heats the iron", "lifts the hammer", "shapes the blade", "cools the metal",
                 "grinds the edge", "fits the handle", "tests the knife"),
                ("opens the watch", "removes the spring", "cleans the gears", "replaces a screw", "oils the wheel",
                 "winds the key", "hears it tick", "returns it to the owner"),
            ),
        ),
        "forest": Theme(
            agents=(
                "fox", "owl", "hunter", "bear", "ranger", "squirrel", "wolf", "woodcutter", "deer", "badger", "hermit",
                "woodpecker", "botanist", "trapper", "hedgehog", "raven",
            ),
            verbs=(
                "follows", "hides", "watches", "buries", "finds", "tracks", "drags", "climbs", "sniffs", "collects",
                "guards", "uproots", "circles", "carries", "nibbles", "discovers",
            ),
            objects=(
                "trail", "acorn", "branch", "nest", "mushroom", "feather", "stump", "berry", "pinecone", "log", "fern",
                "burrow", "antler", "beehive", "twig", "hazelnut",
            ),
            places=(
                "under the oak", "near the stream", "inside the hollow", "deep in the woods", "beyond the clearing",
                "along the ridge", "among the brambles", "below the waterfall",
            ),
            routines=(
                ("hears a noise", "looks around", "climbs the tree", "spots a nest", "feeds the chicks",
                 "watches the moon", "smells the smoke", "flees the valley"),
                ("leaves the den", "sniffs the wind", "follows the tracks", "crosses the stream", "waits in the ferns",
                 "chases a rabbit", "loses the scent", "slinks back hungry"),
                ("takes an axe", "chooses a birch", "clears the brush", "chops the trunk", "shouts a warning",
                 "trims the branches", "stacks the logs", "drags the sled home"),
            ),
        ),
        "kitchen": Theme(
            agents=(
                "cook", "waiter", "grandmother", "dishwasher", "guest", "butler", "nephew", "maid", "chef", "hostess",
                "uncle", "housekeeper", "toddler", "caterer", "pastry cook", "landlady",
            ),
            verbs=(
                "stirs", "boils", "peels", "slices", "burns", "serves", "spills", "salts", "roasts", "chops", "whisks",
                "grates", "tastes", "heats", "garnishes", "drops",
            ),
            objects=(
                "soup", "onion", "potato", "sauce", "pie", "spoon", "carrot", "teapot", "omelette", "ladle", "garlic",
                "noodle", "pancake", "saucepan", "turkey", "biscuit",
            ),
            places=(
                "on the stove", "beside the sink", "in the pantry", "around the table", "near the oven",
                "over the fire", "inside the cupboard", "by the window",
            ),
            routines=(
                ("washes both hands", "chops the onions", "melts the butter", "fries the garlic", "adds the stock",
                 "tastes the soup", "sets the table", "rings the bell"),
                ("reads the recipe", "sifts the flour", "cracks the eggs", "whisks the batter", "greases the tin",
                 "heats the oven", "bakes the cake", "spreads the icing"),
                ("fills the kettle", "lights the stove", "warms the teapot", "measures the leaves", "pours the water",
                 "slices a lemon", "carries the tray", "serves the guests"),
            ),
        ),
        "school": Theme(
            agents=(
                "teacher", "pupil", "librarian", "janitor", "principal", "tutor", "poet", "scholar", "headmaster",
                "student", "professor", "novelist", "caretaker", "classmate", "translator", "spelling champion",
            ),
            verbs=(
                "reads", "borrows", "copies", "erases", "explains", "studies", "forgets", "corrects", "memorizes",
                "writes", "recites", "revises", "summarizes", "illustrates", "grades", "hides",
            ),
            objects=(
                "book", "letter", "map", "pencil", "riddle", "essay", "globe", "poem", "dictionary", "notebook",
                "equation", "ruler", "crayon", "diary", "atlas", "quiz",
            ),
            places=(
                "in the library", "outside the classroom", "against the blackboard", "during the lesson",
                "behind the gymnasium", "in the corridor", "beneath the desk", "at the assembly",
            ),
            routines=(
                ("packs a satchel", "catches the bus", "finds a desk", "sharpens a pencil", "raises a hand",
                 "answers the question", "finishes the test", "runs outside to play"),
                ("enters the library", "searches the shelves", "borrows a novel", "turns the pages", "takes some notes",
                 "drafts an essay", "corrects the spelling", "hands in the paper"),
                ("unlocks the door", "wipes the blackboard", "takes the register", "tells a story",
                 "hands out the paper", "collects the homework", "marks the essays", "switches off the lamps"),
            ),
        ),
        "city": Theme(
            agents=(
                "driver", "tourist", "policeman", "cyclist", "musician", "journalist", "painter", "mayor", "banker",
                "architect", "courier", "street sweeper", "commuter", "detective", "reporter", "bus conductor",
            ),
            verbs=(
                "photographs", "crosses", "inspects", "admires", "blocks", "sketches", "visits", "cleans", "designs",
                "follows", "films", "demolishes", "restores", "vandalizes", "describes", "guards",
            ),
            objects=(
                "bridge", "statue", "tram", "tower", "window", "street", "museum", "bicycle", "billboard", "taxi",
                "skyscraper", "fountain", "parcel", "monument", "subway", "balcony",
            ),
            places=(
                "near the station", "above the canal", "past the theatre", "opposite the bank", "at the crossroads",
                "outside the town hall", "below the overpass", "around the corner",
            ),
            routines=(
                ("leaves the hotel", "unfolds a map", "asks for directions", "boards the tram", "visits the museum",
                 "buys a postcard", "eats some noodles", "hails a taxi"),
                ("tunes the violin", "walks to the square", "opens the case", "plays a waltz", "bows to the crowd",
                 "collects the change", "packs the music", "rides the last train"),
                ("wakes to an alarm", "irons a shirt", "buys a newspaper", "waits on the platform",
                 "squeezes into the carriage", "answers a call", "rides the elevator", "sits at a desk"),
            ),
        ),
        "castle": Theme(
            agents=(
                "knight", "queen", "jester", "squire", "wizard", "blind minstrel", "archer", "prince", "gatekeeper",
                "duchess", "falconer", "prisoner", "alchemist", "herald", "page boy", "dragon",
            ),
            verbs=(
                "defends", "steals", "polishes", "curses", "inherits", "conceals", "presents", "admires", "breaks",
                "guards", "demands", "enchants", "seizes", "blesses", "melts", "returns",
            ),
            objects=(
                "crown", "sword", "shield", "banner", "goblet", "throne", "scroll", "armour", "tapestry", "dagger",
                "potion", "jewel", "drawbridge", "helmet", "torch", "chalice",
            ),
            places=(
                "in the dungeon", "on the battlements", "before the throne", "across the moat", "inside the armoury",
                "at the banquet", "atop the tower", "through the secret passage",
            ),
            routines=(
                ("buckles the armour", "mounts the horse", "crosses the moat", "rides through the night",
                 "meets a rival", "wins the duel", "bows to the queen", "sleeps by the hearth"),
                ("steals a key", "creeps past the guard", "unlocks the cell", "frees a friend", "climbs the wall",
                 "swims the moat", "hides in a cart", "escapes to the coast"),
                ("sorts the herbs", "grinds the root", "stirs the cauldron", "whispers a spell", "watches the steam",
                 "bottles the potion", "labels the flask", "locks the cabinet"),
            ),
        ),
        "railway": Theme(
            agents=(
                "stationmaster", "conductor", "signalman", "passenger", "stoker", "ticket inspector", "train driver",
                "luggage clerk", "fireman", "traveller", "greaser", "points operator", "tea seller", "night watchman",
                "surveyor", "track worker",
            ),
            verbs=(
                "stamps", "delays", "couples", "signals", "boards", "misses", "polishes", "checks", "stops",
                "announces", "shovels", "stokes", "loses", "reserves", "derails", "oils",
            ),
            objects=(
                "ticket", "locomotive", "whistle", "carriage", "suitcase", "timetable", "signal", "boiler", "rail",
                "trunk", "tunnel", "coal", "sleeper", "flag", "trolley", "freight",
            ),
            places=(
                "on platform nine", "beside the tracks", "in the waiting room", "under the station clock",
                "at the junction", "inside the dining car", "past the level crossing", "near the signal box",
            ),
            routines=(
                ("buys a ticket", "finds the platform", "boards the train", "stows the luggage", "opens a novel",
                 "eats a sandwich", "dozes by the window", "misses the stop"),
                ("checks the boiler", "shovels the coal", "tests the brakes", "blows the whistle", "releases the steam",
                 "leaves the station", "slows for the bend", "arrives on time"),
                ("walks the line", "inspects the rails", "finds a crack", "waves a red flag", "stops the express",
                 "bolts a new plate", "clears the tools", "signals the driver"),
            ),
        ),
        "hospital": Theme(
            agents=(
                "nurse", "surgeon", "patient", "midwife", "pharmacist", "visitor", "ambulance driver", "dentist",
                "matron", "orderly", "receptionist", "optician", "volunteer", "medical student", "radiographer",
                "therapist",
            ),
            verbs=(
                "sterilizes", "prescribes", "examines", "wheels", "labels", "bandages", "replaces", "records",
                "swallows", "adjusts", "delivers", "unwraps", "requests", "mislays", "prepares", "folds",
            ),
            objects=(
                "thermometer", "bandage", "stretcher", "medicine", "needle", "chart", "crutch", "pillow", "blanket",
                "stethoscope", "wheelchair", "syringe", "scalpel", "gown", "vial", "splint",
            ),
            places=(
                "in the ward", "beside the bed", "down the corridor", "at the front desk", "near the operating room",
                "behind the curtain", "outside the clinic", "in the recovery room",
            ),
            routines=(
                ("reads the chart", "scrubs both arms", "greets the patient", "takes a temperature",
                 "checks the pulse", "changes the dressing", "writes a note", "dims the light"),
                ("feels unwell", "calls the clinic", "waits in line", "describes the pain", "opens wide",
                 "receives a prescription", "thanks the doctor", "goes home to rest"),
                ("hears the siren", "opens the doors", "lifts the stretcher", "runs down the hall",
                 "puts on the gloves", "closes the wound", "removes the mask", "speaks to the family"),
            ),
        ),
        "theatre": Theme(
            agents=(
                "actor", "dancer", "director", "violinist", "stagehand", "magician", "playwright", "singer", "usher",
                "costume maker", "puppeteer", "critic", "acrobat", "pianist", "understudy", "prompter",
            ),
            verbs=(
                "rehearses", "performs", "applauds", "designs", "forgets", "tunes", "sews", "reviews", "lifts",
                "interrupts", "juggles", "rewrites", "conducts", "borrows", "paints", "praises",
            ),
            objects=(
                "costume", "script", "violin", "curtain", "mask", "spotlight", "puppet", "piano", "wig", "prop",
                "trumpet", "drum", "melody", "trapdoor", "backdrop", "slipper",
            ),
            places=(
                "on the stage", "in the wings", "behind the scenery", "from the balcony", "in the orchestra pit",
                "at the dress rehearsal", "inside the dressing room", "before the interval",
            ),
            routines=(
                ("learns the lines", "puts on a wig", "paints a moustache", "waits in the wings",
                 "walks into the light", "forgets a word", "invents a speech", "takes a bow"),
                ("shuffles the cards", "asks for a volunteer", "waves the wand", "saws a box in half",
                 "releases a dove", "vanishes in smoke", "appears in the balcony", "accepts the applause"),
                ("stretches both legs", "laces the shoes", "counts the beat", "leaps across the stage",
                 "spins on one foot", "lands without a sound", "curtsies to the audience", "soaks the sore feet"),
            ),
        ),
        "mountain": Theme(
            agents=(
                "climber", "guide", "goatherd", "skier", "monk", "eagle", "geologist", "sherpa", "mountaineer",
                "snow leopard", "hiker", "yak", "explorer", "rescuer", "miner", "marmot",
            ),
            verbs=(
                "ascends", "maps", "crosses", "photographs", "secures", "abandons", "reaches", "avoids", "melts",
                "explores", "drags", "spots", "digs out", "carries", "tests", "names",
            ),
            objects=(
                "glacier", "tent", "boulder", "pickaxe", "backpack", "summit", "avalanche", "crystal", "sledge",
                "stove", "icicle", "cave", "snowshoe", "cliff", "goggles", "fossil",
            ),
            places=(
                "above the clouds", "at base camp", "on the north face", "inside the crevasse", "below the summit",
                "along the ledge", "near the monastery", "across the scree",
            ),
            routines=(
                ("packs the rope", "leaves the camp", "crosses the glacier", "climbs the icy wall", "rests on a ledge",
                 "reaches the summit", "plants a flag", "starts the long descent"),
                ("straps on the skis", "rides the lift", "adjusts the goggles", "pushes off the ridge",
                 "carves through the powder", "jumps a gully", "tumbles into a drift", "laughs in the lodge"),
                ("studies the rock", "takes a hammer", "chips at the seam", "finds a fossil", "brushes off the dust",
                 "sketches the layers", "wraps the sample", "marks the map"),
            ),
        ),
        "laboratory": Theme(
            agents=(
                "chemist", "physicist", "astronomer", "biologist", "technician", "inventor", "robot", "assistant",
                "mathematician", "researcher", "geneticist", "statistician", "programmer", "zoologist",
                "laboratory mouse", "visiting expert",
            ),
            verbs=(
                "measures", "calibrates", "observes", "freezes", "dilutes", "simulates", "records", "weighs",
                "predicts", "isolates", "magnifies", "spills", "analyzes", "invents", "photographs", "publishes",
            ),
            objects=(
                "microscope", "beaker", "magnet", "telescope", "battery", "sample", "laser", "circuit", "prism",
                "formula", "theory", "molecule", "computer", "sensor", "flask", "pendulum",
            ),
            places=(
                "in the clean room", "under the microscope", "inside the freezer", "at the control panel",
                "next to the centrifuge", "behind the safety glass", "in the observatory", "on the test bench",
            ),
            routines=(
                ("forms a hypothesis", "designs the experiment", "weighs the powder", "heats the solution",
                 "records the reading", "repeats the trial", "plots the results", "publishes a paper"),
                ("points the telescope", "focuses the lens", "finds a faint star", "measures the light",
                 "notes the position", "compares the charts", "names the comet", "sleeps through the day"),
                ("sketches a machine", "solders the circuit", "connects the battery", "flips the switch",
                 "sees the sparks", "replaces the fuse", "tries once again", "shouts with joy"),
            ),
        ),
    },
)
