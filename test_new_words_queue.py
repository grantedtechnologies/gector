"""Mocked checks for the new-words queue. No real Cosmos or Redis."""

from azure.cosmos.exceptions import CosmosResourceExistsError, CosmosResourceNotFoundError

from granted_shared import new_words_queue as queue


class FakeCosmos:
    def __init__(self, docs=None, fail=False):
        self.docs = dict(docs or {})
        self.fail = fail
        self.deleted = []

    def _boom(self):
        if self.fail:
            raise RuntimeError("cosmos down")

    def read_item(self, item, partition_key):
        self._boom()
        if item not in self.docs:
            raise CosmosResourceNotFoundError(message="missing")
        return dict(self.docs[item])

    def create_item(self, doc):
        self._boom()
        if doc["id"] in self.docs:
            raise CosmosResourceExistsError(message="exists")
        self.docs[doc["id"]] = dict(doc)
        return doc

    def patch_item(self, item, partition_key, patch_operations):
        self._boom()
        doc = self.docs[item]
        for op in patch_operations:
            path = op["path"].lstrip("/")
            if op["op"] == "incr":
                doc[path] = int(doc.get(path) or 0) + op["value"]
            elif op["op"] == "set":
                doc[path] = op["value"]
            elif op["op"] == "add" and path.endswith("/-"):
                key = path[:-2]
                doc.setdefault(key, []).append(op["value"])
        return doc

    def delete_item(self, item, partition_key):
        self._boom()
        if item not in self.docs:
            raise CosmosResourceNotFoundError(message="missing")
        self.deleted.append(item)
        del self.docs[item]

    def query_items(self, query, parameters, enable_cross_partition_query=True):
        self._boom()
        status = parameters[0]["value"]
        return [dict(doc) for doc in self.docs.values() if doc.get("status") == status]


class FakeRedis:
    def __init__(self, scores=None, fail=False):
        self.scores = dict(scores or {})
        self.fail = fail

    def _boom(self):
        if self.fail:
            raise RuntimeError("redis down")

    def zincrby(self, key, amount, member):
        self._boom()
        self.scores[member] = self.scores.get(member, 0) + amount
        return self.scores[member]

    def zadd(self, key, mapping):
        self._boom()
        self.scores.update(mapping)

    def zrange(self, key, start, end):
        self._boom()
        return list(self.scores)

    def zrem(self, key, member):
        self._boom()
        self.scores.pop(member, None)

    def zscore(self, key, member):
        self._boom()
        return self.scores.get(member)


def _setup(main=None, new=None, redis=None):
    queue.configure(
        main_container=main or FakeCosmos(),
        new_container=new or FakeCosmos(),
        redis_client=redis or FakeRedis(),
    )


def _miss(lemma="kelp"):
    return {
        "lemma": lemma,
        "pos": "NOUN",
        "sentence": "The kelp forest is wide.",
        "reason": "not_in_table",
    }


def _teacher_request(misses):
    """Stand-in for a request: queue work must never change the result."""
    queue.record_misses(misses)
    return {"text": "unchanged", "ok": True}


def setup_function():
    _setup()


def teardown_function():
    queue.configure()


def test_new_miss_creates_doc_and_redis_entry():
    new = FakeCosmos()
    redis = FakeRedis()
    _setup(new=new, redis=redis)

    queue.record_misses([_miss()])

    assert new.docs["kelp"]["count"] == 1
    assert new.docs["kelp"]["status"] == "pending"
    assert new.docs["kelp"]["content"] == "kelp"
    assert redis.zscore(queue.REDIS_KEY, "kelp") == 1


def test_repeat_miss_increments_both():
    new = FakeCosmos()
    redis = FakeRedis()
    _setup(new=new, redis=redis)

    queue.record_misses([_miss()])
    queue.record_misses([_miss()])

    assert new.docs["kelp"]["count"] == 2
    assert redis.zscore(queue.REDIS_KEY, "kelp") == 2


def test_word_already_in_main_container_is_skipped():
    main = FakeCosmos({"kelp": {"id": "kelp", "word": "kelp", "Senses": []}})
    new = FakeCosmos()
    redis = FakeRedis()
    _setup(main=main, new=new, redis=redis)

    queue.record_misses([_miss()])

    assert new.docs == {}
    assert redis.scores == {}


def test_redis_down_still_writes_cosmos_and_request_succeeds():
    new = FakeCosmos()
    redis = FakeRedis(fail=True)
    _setup(new=new, redis=redis)

    result = _teacher_request([_miss()])

    assert result == {"text": "unchanged", "ok": True}
    assert new.docs["kelp"]["count"] == 1


def test_cosmos_down_writes_nothing_to_redis_and_request_succeeds():
    new = FakeCosmos(fail=True)
    redis = FakeRedis()
    _setup(new=new, redis=redis)

    result = _teacher_request([_miss()])

    assert result == {"text": "unchanged", "ok": True}
    assert redis.scores == {}


def test_reconcile_fixes_redis_from_cosmos():
    new = FakeCosmos(
        {
            "kelp": {"id": "kelp", "lemma": "kelp", "count": 4, "status": "pending"},
        }
    )
    redis = FakeRedis({"kelp": 1, "ghost": 9})
    _setup(new=new, redis=redis)

    queue.reconcile_redis_from_cosmos()

    assert redis.zscore(queue.REDIS_KEY, "kelp") == 4
    assert "ghost" not in redis.scores


def test_finalize_refuses_incomplete_word():
    main = FakeCosmos(
        {
            "bed": {
                "id": "bed",
                "word": "bed",
                "Senses": [{"Synset": "bed.n.01", "Vector": None, "Blocked": False}],
            }
        }
    )
    new = FakeCosmos({"bed": {"id": "bed", "lemma": "bed", "count": 1, "status": "pending"}})
    redis = FakeRedis({"bed": 1})
    _setup(main=main, new=new, redis=redis)

    assert queue.finalize_new_word("bed") is False
    assert "bed" in new.docs
    assert redis.zscore(queue.REDIS_KEY, "bed") == 1


def test_finalize_complete_word_deletes_cosmos_then_redis_and_is_safe_twice():
    main = FakeCosmos(
        {
            "kelp": {
                "id": "kelp",
                "word": "kelp",
                "Senses": [{"Synset": "kelp.n.01", "Vector": [0.1, 0.2], "Blocked": False}],
            }
        }
    )
    new = FakeCosmos({"kelp": {"id": "kelp", "lemma": "kelp", "count": 2, "status": "pending"}})
    redis = FakeRedis({"kelp": 2})
    _setup(main=main, new=new, redis=redis)

    assert queue.finalize_new_word("kelp") is True
    assert "kelp" not in new.docs
    assert new.deleted == ["kelp"]
    assert "kelp" not in redis.scores

    assert queue.finalize_new_word("kelp") is True
    assert "kelp" not in redis.scores
