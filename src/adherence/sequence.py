"""The sequence rule: observations -> intake episodes, one rule per dose form.

PROVISIONAL (team sign-off pending, see docs/MEDICATION_LABELLING_SPEC.md):

  tablet           touch -> pill contact(s) -> drink within T s
  liquid / direct  touch -> the same bottle at the mouth (no water needed)
  liquid / spoon   touch -> pour -> spoon to the mouth x n
  liquid / cup     touch -> pour -> cup to the mouth x n

The dose form comes from the schedule; the camera never guesses it.

Why the guards exist (Clemson Cafeteria, train split): during a meal a bite
happens every ~11 s, so "a hand-to-mouth soon after the container was touched"
is very often just the next bite. Two guards turn such cases into
Unconfirmed instead of Taken:
  * count guard  -- more mouth contacts than the scheduled count (+ slack);
  * meal guard   -- several quick contacts just before the touch or just after
                    the episode, i.e. the person is eating.
Both send the clip to the VLM / caregiver; neither ever says "Taken".

This is a batch function over a time-sorted list, so it is easy to test. The
live monitor buffers its (tiny) observation records and calls it when a dose
window closes.
"""

from .events import (EPISODE_COMPLETE, EPISODE_EATING_LIKE, EPISODE_INCOMPLETE, KIND_DRINK,
                     KIND_SHORT, KIND_UNKNOWN, ContainerTouch, Episode, MouthContact, Pour)

FORMS = ("tablet", "liquid")
METHODS = {"tablet": ("oral",), "liquid": ("direct", "spoon", "cup")}


def _split(observations):
    touches = sorted((o for o in observations if isinstance(o, ContainerTouch)), key=lambda o: o.t)
    contacts = sorted((o for o in observations if isinstance(o, MouthContact)), key=lambda o: o.t_start)
    pours = sorted((o for o in observations if isinstance(o, Pour)), key=lambda o: o.t_start)
    return touches, contacts, pours


def _hand_ok(contact, touch):
    """A contact may continue an episode if it is by the touching hand (or a hand is unknown)."""
    return touch.hand == "any" or contact.hand in ("any", touch.hand, "both")


def _quick_contacts(contacts, t_from, t_to, exclude):
    return [c for c in contacts if t_from <= c.t_start < t_to and c.kind in (KIND_SHORT, KIND_UNKNOWN)
            and id(c) not in exclude]


def _apply_guards(ep, used, contacts, n_expected, cfg):
    s = cfg.sequence
    if ep.status != EPISODE_COMPLETE:
        return ep
    if ep.n_mouth_contacts > n_expected + s.extra_contacts_allowed:
        ep.status, ep.reason = EPISODE_EATING_LIKE, "too_many_contacts"
        return ep
    if s.meal_guard_enabled:
        before = _quick_contacts(contacts, ep.t_touch - s.meal_window_s, ep.t_touch, used)
        after = _quick_contacts(contacts, ep.t_end, ep.t_end + s.meal_window_s, used)
        if len(before) >= s.meal_min_contacts or len(after) >= s.meal_min_contacts:
            ep.meal_context = True
            ep.status, ep.reason = EPISODE_EATING_LIKE, "meal_context"
    return ep


def direct_from_spot(contact, pc):
    """Pill-path check (PROVISIONAL): did the hand go straight from the medicine spot to the mouth?"""
    a = contact.approach
    if a is None:
        return pc.get("unknown_approach", "reject") == "allow"
    if not a.from_zone:
        return False
    if a.travel_s is not None and a.travel_s > float(pc.max_travel_s):
        return False
    if a.straightness is not None and a.straightness < float(pc.min_straightness):
        return False
    return True


def _tablet(touch, contacts, n_expected, cfg):
    s = cfg.sequence
    pc = s.get("pill_path_check") if hasattr(s, "get") else None
    path_check = bool(pc and pc.get("enabled"))
    pills, drink, used = [], None, set()
    path_failed = False
    for c in contacts:
        if c.t_start < touch.t:
            continue
        if c.kind == KIND_DRINK:
            if pills and c.t_start - pills[-1].t_end <= s.drink_within_s:
                drink = c
                used.add(id(c))
            break  # a drink ends the pill phase either way
        if not _hand_ok(c, touch):
            continue
        gap_ref = pills[-1].t_end if pills else touch.t
        limit = s.between_pill_contacts_max_s if pills else s.touch_to_first_mouth_max_s
        if c.t_start - gap_ref > limit:
            break
        if path_check and not pills and not direct_from_spot(c, pc):
            path_failed = True     # the first pill must come straight from the spot; this one did not
            continue
        pills.append(c)
        used.add(id(c))
    end = drink.t_end if drink else (pills[-1].t_end if pills else touch.t)
    ep = Episode(form="tablet", method="oral", t_touch=touch.t, t_end=end,
                 status=EPISODE_COMPLETE, n_mouth_contacts=len(pills), has_drink=drink is not None,
                 evidence=[touch] + pills + ([drink] if drink else []))
    if not pills:
        ep.status, ep.reason = EPISODE_INCOMPLETE, ("pill_path_not_direct" if path_failed else "no_mouth_contact")
    elif s.tablet_requires_drink and drink is None:
        ep.status, ep.reason = EPISODE_INCOMPLETE, "no_drink"
    return ep, used


def _liquid_direct(touch, contacts, n_expected, cfg):
    s = cfg.sequence
    sips, used, water = [], set(), []
    min_len = getattr(s, "direct_min_contact_s", None)
    for c in contacts:
        if c.t_start < touch.t or not _hand_ok(c, touch):
            continue
        if min_len is not None and not sips and c.t_end - c.t_start < float(min_len):
            continue   # a blip at the mouth is not a sip from the bottle (PROVISIONAL, off by default)
        gap_ref = (water or sips)[-1].t_end if sips else touch.t
        limit = s.between_pill_contacts_max_s if sips else s.carry_to_mouth_max_s
        if c.t_start - gap_ref > limit:
            break
        if sips and c.kind == KIND_DRINK and len(sips) >= n_expected:
            # A drink after the bottle sip(s) is water to wash it down: allowed,
            # not counted as an extra contact (iteration 1 fix, see results/).
            water.append(c)
            used.add(id(c))
            continue
        sips.append(c)
        used.add(id(c))
    end = (water or sips)[-1].t_end if sips else touch.t
    ep = Episode(form="liquid", method="direct", t_touch=touch.t, t_end=end,
                 status=EPISODE_COMPLETE, n_mouth_contacts=len(sips),
                 has_drink=bool(water) or any(c.kind == KIND_DRINK for c in sips),
                 evidence=[touch] + sips + water)
    if not sips:
        ep.status, ep.reason = EPISODE_INCOMPLETE, "no_mouth_contact"
    return ep, used


def _liquid_poured(touch, contacts, pours, n_expected, method, cfg):
    s = cfg.sequence
    pour = next((p for p in pours if touch.t - 2.0 <= p.t_start <= touch.t + s.touch_to_first_mouth_max_s), None)
    if pour is None and s.spoon_requires_pour:
        ep = Episode(form="liquid", method=method, t_touch=touch.t, t_end=touch.t,
                     status=EPISODE_INCOMPLETE, reason="no_pour", evidence=[touch])
        return ep, set()
    start_ref = pour.t_end if pour else touch.t
    spoons, used = [], set()
    for c in contacts:
        if c.t_start < start_ref:
            continue
        # The spoon/cup goes to the mouth in the hand that handled the bottle;
        # a face touch by the other hand is not a spoonful (iteration 1 fix).
        if not _hand_ok(c, touch):
            continue
        if method == "spoon" and c.kind == KIND_DRINK and spoons:
            continue  # water after the medicine: allowed, not counted
        gap_ref = spoons[-1].t_end if spoons else start_ref
        limit = s.between_spoon_contacts_max_s if spoons else s.pour_to_mouth_max_s
        if c.t_start - gap_ref > limit:
            break
        spoons.append(c)
        used.add(id(c))
    end = spoons[-1].t_end if spoons else start_ref
    ep = Episode(form="liquid", method=method, t_touch=touch.t, t_end=end,
                 status=EPISODE_COMPLETE, n_mouth_contacts=len(spoons), has_pour=pour is not None,
                 evidence=[touch] + ([pour] if pour else []) + spoons)
    if not spoons:
        ep.status, ep.reason = EPISODE_INCOMPLETE, "no_mouth_contact"
    return ep, used


def find_episodes(observations, form, method, n_expected, cfg):
    """All intake episodes in ``observations`` for a dose of this form/method.

    One episode starts at each container touch that is not already inside an
    earlier episode. Returns a list of Episode, in time order.
    """
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}; expected one of {FORMS}")
    if method not in METHODS[form]:
        raise ValueError(f"method {method!r} not valid for {form}; expected one of {METHODS[form]}")
    n_expected = max(1, int(n_expected))
    touches, contacts, pours = _split(observations)
    episodes, busy_until = [], float("-inf")
    for touch in touches:
        if touch.t <= busy_until:
            continue
        if form == "tablet":
            ep, used = _tablet(touch, contacts, n_expected, cfg)
        elif method == "direct":
            ep, used = _liquid_direct(touch, contacts, n_expected, cfg)
        else:
            ep, used = _liquid_poured(touch, contacts, pours, n_expected, method, cfg)
        ep = _apply_guards(ep, used, contacts, n_expected, cfg)
        episodes.append(ep)
        # Re-touches while the episode is still going (putting the bottle back,
        # closing the organiser) belong to it, not to a new episode.
        busy_until = max(ep.t_end, touch.t) + 5.0
    return episodes
